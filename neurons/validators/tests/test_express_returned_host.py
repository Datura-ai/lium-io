"""DAH-9226: a check the express lane runs because a host's reports resumed."""

import asyncio
import time
from collections.abc import Callable
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from core.express_lane import RETURNED_HOST_MAX_IN_FLIGHT
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.check_requests import OPEN_CHECK_REQUESTS_HASH, CheckRequestReason, OpenCheckRequest
from services.miner_service import MinerService
from services.node_check_locks import NodeOfMiner
from services.task.models import JobResult
from test_express_lane import (  # noqa: F401  (job_files_root is autouse)
    _Harness,
    _job_result,
    _Neuron,
    _portal_executor,
    _rented_executor,
    job_files_root,
)
from test_express_recheck_wave import WAVE_BATCH, _Stand

from services import check_requests

pytest_plugins = ["fixtures.incentive_fixtures", "fixtures.rest_miner_fixtures"]

NOTHING_RENTED = RentedExecutorsResponse(executors={})
LONG_AGO_SECONDS = 7 * 86400


@pytest.fixture
def miner_task_result():
    return _job_result


class _Lane(_Harness):
    """The lane between two waves, with its miners' long-known nodes; every check fails unless told otherwise."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *known_nodes: str, central: bool = True) -> None:
        super().__init__(
            monkeypatch,
            {"miner-a": [_portal_executor(node, registered_seconds_ago=LONG_AGO_SECONDS) for node in known_nodes]},
            [_Neuron("miner-a")],
        )
        self.known_nodes = known_nodes
        self.passing_nodes: set[str] = set()
        self.job_for = lambda payload, executor_id: {
            "results": [
                _job_result(
                    executor_id,
                    score=1.0 if executor_id in self.passing_nodes else 0.0,
                    job_batch_id=payload.job_batch_id,
                )
            ]
        }
        if central:
            self.lane.subtensor_client.hotkeys_routed_via_central_miner = frozenset({"miner-a"})
        self.miner_service.spec_publisher.passing_executor_ids = set()

    async def let_hosts_return(self, *nodes: str) -> None:
        await self.redis_service.mark_executors_validated(list(self.known_nodes))
        for node in nodes:
            self.lane.request_returned_host_check(node)

    def let_the_retry_wait_pass(self, node: str) -> None:
        self.lane._recheck_pending[node].not_before = 0.0

    def add_node(self, node: str) -> None:
        self.portal_api.get_all_executors.return_value["miner-a"].append(_portal_executor(node))

    def checked_nodes(self) -> list[str]:
        return [call.kwargs["executor_id"] for call in self.miner_service.request_job_to_miner.await_args_list]

    def is_request_open(self, node: str) -> bool:
        return node in self.lane._returned_hosts or node in self.lane._recheck_pending or node in self.lane._recheck_runs


@pytest.fixture
def lane_of(monkeypatch, wallet) -> Callable[..., _Lane]:
    return lambda *nodes, **options: _Lane(monkeypatch, *nodes, **options)


@pytest.mark.asyncio
async def test_a_returned_host_is_checked_in_full_and_a_pass_ends_the_request(lane_of) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    harness.passing_nodes = {node}
    await harness.let_hosts_return(node)

    assert await harness.tick_and_settle() == 1
    assert await harness.tick_and_settle() == 0

    assert harness.miner_service.request_job_to_miner.await_args.kwargs["first_pass"] is False
    assert not harness.is_request_open(node)
    assert harness.miner_service.spec_publisher.passing_executor_ids == {node}


@pytest.mark.asyncio
async def test_a_failed_check_of_a_returned_host_runs_once_more_and_then_the_request_ends(lane_of) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    await harness.let_hosts_return(node)

    assert await harness.tick_and_settle() == 1
    assert await harness.tick_and_settle() == 0  # it waits before the second run
    harness.let_the_retry_wait_pass(node)
    assert await harness.tick_and_settle() == 1

    assert not harness.is_request_open(node)
    assert await harness.tick_and_settle() == 0


@pytest.mark.asyncio
async def test_a_returned_host_that_is_no_longer_listed_ends_its_request(lane_of) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    await harness.let_hosts_return(node)
    await harness.tick_and_settle()
    assert harness.lane.find_listed_node(node) == NodeOfMiner.of("miner-a", node)

    harness.portal_api.get_all_executors.return_value = {"miner-a": []}
    await harness.tick_and_settle()

    assert not harness.is_request_open(node)
    assert harness.lane.find_listed_node(node) is None


@pytest.mark.asyncio
async def test_a_providers_request_made_during_the_check_stays_and_gets_its_own_run(lane_of) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    harness.passing_nodes = {node}
    await harness.let_hosts_return(node)
    harness.release.clear()
    await harness.lane.tick()

    await harness.redis_service.request_executor_recheck(node)
    harness.release.set()
    await asyncio.gather(*harness.lane._tasks)

    assert await harness.redis_service.get_executor_recheck_requests() == {node}
    assert await harness.tick_and_settle() == 1
    assert await harness.redis_service.get_executor_recheck_requests() == set()


@pytest.mark.asyncio
async def test_a_providers_request_after_a_failed_run_starts_at_once_with_both_its_runs(lane_of) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    await harness.let_hosts_return(node)
    await harness.tick_and_settle()  # fails; the repeat would wait

    await harness.redis_service.request_executor_recheck(node)

    assert await harness.tick_and_settle() == 1
    assert await harness.redis_service.get_executor_recheck_requests() == {node}
    harness.let_the_retry_wait_pass(node)
    assert await harness.tick_and_settle() == 1
    assert await harness.redis_service.get_executor_recheck_requests() == set()


@pytest.mark.asyncio
async def test_a_providers_request_for_a_returned_host_still_queued_as_new_runs(lane_of) -> None:
    node = str(uuid4())
    harness = lane_of()
    harness.add_node(node)
    harness.lane.subtensor_client.get_miners.return_value = []
    await harness.tick_and_settle()  # queued as a new node, its miner does not serve yet
    harness.lane._pending[node].not_before = 0.0
    harness.known_nodes = (node,)
    await harness.let_hosts_return(node)  # by now a cycle has validated it
    harness.lane.backend_client.get_all_rented_executors.return_value = None
    await harness.tick_and_settle()  # chosen as a returned host, not launched
    harness.lane.backend_client.get_all_rented_executors.return_value = NOTHING_RENTED
    harness.lane.subtensor_client.get_miners.return_value = [_Neuron("miner-a")]

    await harness.redis_service.request_executor_recheck(node)

    assert await harness.tick_and_settle() == 1
    assert set(harness.lane._pending) == set()


@pytest.mark.asyncio
async def test_a_returned_host_whose_miner_does_not_serve_is_left_to_the_wave(lane_of) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    harness.lane.subtensor_client.get_miners.return_value = []
    await harness.let_hosts_return(node)

    assert await harness.tick_and_settle() == 0

    assert not harness.is_request_open(node)


@pytest.mark.asyncio
async def test_an_executor_id_two_miners_list_is_nobodys_node(lane_of) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    harness.portal_api.get_all_executors.return_value["miner-b"] = [_portal_executor(node, LONG_AGO_SECONDS)]

    await harness.tick_and_settle()

    assert harness.lane.find_listed_node(node) is None


@pytest.mark.asyncio
async def test_a_run_for_a_providers_request_ends_the_returned_hosts_request_too(lane_of) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    harness.passing_nodes = {node}
    await harness.let_hosts_return(node)
    await harness.redis_service.request_executor_recheck(node)

    assert await harness.tick_and_settle() == 1

    assert not harness.is_request_open(node)
    assert await harness.redis_service.get_executor_recheck_requests() == set()


@pytest.mark.asyncio
async def test_a_new_node_goes_before_returned_hosts_and_they_never_take_more_than_their_slots(lane_of) -> None:
    returned_hosts = [str(uuid4()) for _ in range(65)]
    new_node = str(uuid4())
    harness = lane_of(*returned_hosts)
    await harness.let_hosts_return(*returned_hosts)
    harness.release.clear()

    assert await harness.lane.tick() == RETURNED_HOST_MAX_IN_FLIGHT
    harness.add_node(new_node)
    assert await harness.lane.tick() == 1
    assert await harness.lane.tick() == 0
    await asyncio.sleep(0)

    assert harness.checked_nodes()[-1] == new_node
    harness.release.set()
    await asyncio.gather(*harness.lane._tasks)


@pytest.mark.asyncio
async def test_a_new_node_registered_with_the_return_is_chosen_first(lane_of) -> None:
    returned_hosts = [str(uuid4()) for _ in range(8)]
    new_node = str(uuid4())
    harness = lane_of(*returned_hosts)
    harness.add_node(new_node)
    await harness.let_hosts_return(*returned_hosts)

    assert await harness.tick_and_settle() == 1 + RETURNED_HOST_MAX_IN_FLIGHT

    assert harness.checked_nodes()[0] == new_node


@pytest.mark.asyncio
async def test_a_providers_request_lifts_a_waiting_returned_host_over_the_others(lane_of) -> None:
    returned_hosts = [str(uuid4()) for _ in range(8)]
    asked_for = returned_hosts[-1]
    harness = lane_of(*returned_hosts)
    await harness.let_hosts_return(*returned_hosts)
    await harness.redis_service.request_executor_recheck(asked_for)

    assert await harness.tick_and_settle() == 1 + RETURNED_HOST_MAX_IN_FLIGHT

    assert harness.checked_nodes()[0] == asked_for


@pytest.mark.asyncio
async def test_a_self_hosted_miners_node_is_found_by_the_miners_own_list(lane_of) -> None:
    node = str(uuid4())
    harness = lane_of(central=False)
    harness.miner_service.list_executor_ids.return_value = [node]
    await harness.tick_and_settle()  # its first list
    await harness.tick_and_settle()

    assert harness.lane.find_listed_node(node) == NodeOfMiner.of("miner-a", node)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["passing", "checked-by-wave", "next-wave"])
async def test_a_check_that_became_needless_while_it_waited_does_not_start(lane_of, change: str) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    wave_results = harness.miner_service.wave_results
    wave_results.open(WAVE_BATCH, NOTHING_RENTED)
    await harness.let_hosts_return(node)

    async def change_while_the_rentals_are_read() -> RentedExecutorsResponse:
        if change == "passing":
            harness.miner_service.spec_publisher.passing_executor_ids = {node}
        elif change == "checked-by-wave":
            result = _job_result(node, score=0.0, job_batch_id=WAVE_BATCH)
            wave_results.record_wave_check(NodeOfMiner.of("miner-a", node), "miner-coldkey", result)
        else:
            wave_results.open("2026-12-24 15:15:00", NOTHING_RENTED)
        return NOTHING_RENTED

    harness.lane.backend_client.get_all_rented_executors = AsyncMock(side_effect=change_while_the_rentals_are_read)

    assert await harness.tick_and_settle() == 0

    assert harness.checked_nodes() == []
    assert not harness.is_request_open(node)


@pytest.mark.asyncio
async def test_a_rented_returned_host_is_checked_though_it_passed_and_the_wave_has_seen_it(lane_of) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    rented = RentedExecutorsResponse(executors={node: _rented_executor()})
    harness.lane.backend_client.get_all_rented_executors.return_value = rented
    wave_results = harness.miner_service.wave_results
    wave_results.open(WAVE_BATCH, rented)
    wave_results.record_wave_check(
        NodeOfMiner.of("miner-a", node), "miner-coldkey", _job_result(node, score=1.0, job_batch_id=WAVE_BATCH)
    )
    harness.miner_service.spec_publisher.passing_executor_ids = {node}
    passed_as_rented = _job_result(node, score=1.0, job_batch_id=WAVE_BATCH).model_copy(update={"is_rented": True})
    harness.job_for = lambda payload, executor_id: {"results": [passed_as_rented]}
    await harness.let_hosts_return(node)

    assert await harness.tick_and_settle() == 1
    assert not harness.is_request_open(node)


@pytest.mark.asyncio
async def test_a_rented_returned_host_that_waited_into_the_next_wave_is_left_to_it(lane_of) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    rented = RentedExecutorsResponse(executors={node: _rented_executor()})
    harness.miner_service.wave_results.open(WAVE_BATCH, rented)
    await harness.let_hosts_return(node)

    async def next_wave_begins_while_the_rentals_are_read() -> RentedExecutorsResponse:
        harness.miner_service.wave_results.open("2026-12-24 15:15:00", rented)
        return rented

    harness.lane.backend_client.get_all_rented_executors = AsyncMock(
        side_effect=next_wave_begins_while_the_rentals_are_read
    )

    assert await harness.tick_and_settle() == 0
    assert not harness.is_request_open(node)


@pytest.mark.asyncio
async def test_a_host_that_returns_during_a_providers_last_run_still_gets_its_own_check(lane_of) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    await harness.let_hosts_return()
    await harness.redis_service.request_executor_recheck(node)
    await harness.tick_and_settle()  # fails: the host is down
    harness.let_the_retry_wait_pass(node)
    harness.release.clear()
    await harness.lane.tick()  # the last run of the provider's request

    harness.lane.request_returned_host_check(node)
    harness.release.set()
    await asyncio.gather(*harness.lane._tasks)
    harness.passing_nodes = {node}

    assert await harness.redis_service.get_executor_recheck_requests() == set()
    assert await harness.tick_and_settle() == 1
    assert not harness.is_request_open(node)


@pytest.mark.asyncio
async def test_a_returned_host_another_miner_lists_too_by_now_is_not_checked(lane_of) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    rented = RentedExecutorsResponse(executors={node: _rented_executor()})
    harness.lane.backend_client.get_all_rented_executors.return_value = rented
    await harness.let_hosts_return(node)
    harness.portal_api.get_all_executors.return_value["miner-b"] = [_portal_executor(node, LONG_AGO_SECONDS)]

    assert await harness.tick_and_settle() == 0
    assert not harness.is_request_open(node)


@pytest.mark.asyncio
async def test_requests_that_still_wait_when_the_next_wave_begins_are_all_dropped(lane_of) -> None:
    returned_hosts = [str(uuid4()) for _ in range(9)]
    harness = lane_of(*returned_hosts)
    harness.miner_service.wave_results.open(WAVE_BATCH, NOTHING_RENTED)
    await harness.let_hosts_return(*returned_hosts)

    harness.miner_service.wave_results.open("2026-12-24 15:15:00", NOTHING_RENTED)

    assert await harness.tick_and_settle() == 0
    assert harness.lane._returned_hosts == {}


@pytest.mark.asyncio
async def test_a_returned_host_that_failed_before_the_next_wave_gets_a_full_budget_later(lane_of) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    await harness.let_hosts_return(node)
    await harness.tick_and_settle()
    harness.miner_service.wave_results.open(WAVE_BATCH, NOTHING_RENTED)

    assert await harness.tick_and_settle() == 0

    assert not harness.is_request_open(node)


@pytest.mark.asyncio
async def test_a_providers_request_for_a_rented_returned_host_still_runs(lane_of) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    rented = RentedExecutorsResponse(executors={node: _rented_executor()})
    harness.lane.backend_client.get_all_rented_executors.return_value = rented
    await harness.let_hosts_return(node)
    await harness.redis_service.request_executor_recheck(node)

    assert await harness.tick_and_settle() == 1


@pytest.mark.asyncio
async def test_a_returned_host_never_enters_the_queue_the_wave_leaves_out(lane_of) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    await harness.let_hosts_return(node)
    harness.release.clear()

    await harness.lane.tick()

    assert set(harness.miner_service.express_queued) == set()
    harness.release.set()
    await asyncio.gather(*harness.lane._tasks)


@pytest.mark.asyncio
async def test_a_request_opens_a_record_with_its_own_reason(lane_of) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    recorder = harness.lane.check_requests
    recorder.redis_service = harness.redis_service

    harness.lane.request_returned_host_check(node)
    await asyncio.gather(*check_requests.background_writes)

    [stored] = (await harness.redis_service.hgetall(OPEN_CHECK_REQUESTS_HASH)).values()
    assert OpenCheckRequest.model_validate_json(stored).reason is CheckRequestReason.HOST_RETURNED


@pytest.mark.asyncio
async def test_the_repeat_of_a_returned_hosts_check_replaces_the_failure_the_wave_took(
    rest_miner_service: MinerService, monkeypatch, wallet
) -> None:
    node, slow_node = str(uuid4()), str(uuid4())
    stand = _Stand(rest_miner_service, monkeypatch, node, slow_node)
    lane = stand.harness.lane
    rest_miner_service.spec_publisher.passing_executor_ids = set()
    rest_miner_service.wave_results.open(WAVE_BATCH, NOTHING_RENTED)  # the wave has begun, its miner is not asked yet
    await stand.harness.redis_service.mark_executors_validated([node, slow_node])
    lane.request_returned_host_check(node)
    assert await lane.tick() == 1
    await stand.until_checks_started(1)
    stand.start_wave()
    await stand.until_checks_started(2)  # the slow node; the returned one is held by the lane
    assert rest_miner_service.node_locks.is_held_by_express(node)

    stand.checks[0].finish(passed=False)
    await stand.settle_express()
    lane._recheck_pending[node].not_before = time.monotonic()
    assert await lane.tick() == 1
    await stand.until_checks_started(3)
    stand.checks[2].finish(passed=True)
    await stand.settle_express()
    stand.checks[1].finish(passed=True)
    wave = await stand.end_wave()

    assert [check.executor_id for check in stand.checks] == [node, slow_node, node]
    assert {row.executor_info.uuid: row.score for row in wave.results_by_hotkey["miner-a"]} == {node: 1.0, slow_node: 1.0}


@pytest.mark.asyncio
@pytest.mark.parametrize("is_rented", [False, True])
async def test_a_returned_hosts_check_that_fails_across_the_wave_start_still_gets_its_repeat(
    rest_miner_service: MinerService, monkeypatch, wallet, is_rented: bool
) -> None:
    node, slow_node = str(uuid4()), str(uuid4())
    rentals = RentedExecutorsResponse(executors={node: _rented_executor()} if is_rented else {})
    stand = _Stand(rest_miner_service, monkeypatch, node, slow_node)
    lane = stand.harness.lane
    lane.backend_client.get_all_rented_executors.return_value = rentals
    rest_miner_service.spec_publisher.passing_executor_ids = set()
    await stand.harness.redis_service.mark_executors_validated([node, slow_node])
    lane.request_returned_host_check(node)
    assert await lane.tick() == 1
    await stand.until_checks_started(1)

    stand.start_wave(rentals)
    await stand.until_checks_started(2)  # the slow node keeps the wave open
    stand.checks[0].finish(passed=False)
    await stand.settle_express()
    lane._recheck_pending[node].not_before = time.monotonic()
    assert await lane.tick() == 1
    await stand.until_checks_started(3)
    stand.checks[2].finish(passed=True, is_rented=is_rented)
    await stand.settle_express()
    stand.checks[1].finish(passed=True)
    wave = await stand.end_wave()

    assert {row.executor_info.uuid: row.score for row in wave.results_by_hotkey["miner-a"]} == {node: 1.0, slow_node: 1.0}
    assert lane._returned_hosts == {}


# --- which nodes passed their last check ------------------------------------------------------


def _checked(node: str, passed: bool, run_id: int | None) -> JobResult:
    return _job_result(node, score=1.0 if passed else 0.0).model_copy(update={"run_id": run_id})


async def _publish_express(harness: _Lane, result: JobResult) -> None:
    publisher = harness.miner_service.spec_publisher
    if not result.score:  # as the lane does before it publishes a failure
        publisher.express_published.pop(result.executor_info.uuid, None)
    await publisher.publish_machine_specs(
        [result], "miner-a", "miner-coldkey", is_whole_miner_batch=False, is_express_run=True
    )


@pytest.mark.asyncio
async def test_each_published_cycle_replaces_the_passing_nodes(lane_of) -> None:
    passed, failed, withheld, gone = (str(uuid4()) for _ in range(4))
    publisher = lane_of().miner_service.spec_publisher
    publisher.passing_executor_ids = None
    publisher.note_cycle_results("batch", {"miner-a": [_checked(gone, True, 1)]}, set())
    assert publisher.passing_executor_ids == {gone}

    publisher.note_cycle_results("batch", {"miner-a": [_checked(passed, True, 2), _checked(failed, False, 3)]}, {withheld})

    assert publisher.passing_executor_ids == {passed, withheld}


@pytest.mark.asyncio
async def test_an_express_check_changes_the_passing_nodes_only_after_the_first_cycle(lane_of) -> None:
    node = str(uuid4())
    harness = lane_of()
    publisher = harness.miner_service.spec_publisher
    publisher.passing_executor_ids = None
    await _publish_express(harness, _checked(node, True, 1))
    assert publisher.passing_executor_ids is None

    publisher.passing_executor_ids = set()
    await _publish_express(harness, _checked(node, True, 2))
    assert publisher.passing_executor_ids == {node}
    await _publish_express(harness, _checked(node, False, 3))
    assert publisher.passing_executor_ids == set()


@pytest.mark.asyncio
@pytest.mark.parametrize("passed", [True, False])
async def test_an_express_result_that_lands_while_the_cycle_is_published_outlives_the_cycles_older_one(
    lane_of, passed: bool
) -> None:
    node = str(uuid4())
    harness = lane_of()
    publisher = harness.miner_service.spec_publisher
    await _publish_express(harness, _checked(node, passed, run_id=8))

    publisher.note_cycle_results("batch", {"miner-a": [_checked(node, not passed, run_id=7)]}, set())

    assert publisher.passing_executor_ids == ({node} if passed else set())


@pytest.mark.asyncio
async def test_a_cycles_newer_failure_beats_an_earlier_express_pass(lane_of) -> None:
    node = str(uuid4())
    harness = lane_of()
    publisher = harness.miner_service.spec_publisher
    await _publish_express(harness, _checked(node, True, run_id=8))

    publisher.note_cycle_results("batch", {"miner-a": [_checked(node, False, run_id=9)]}, set())

    assert publisher.passing_executor_ids == set()


@pytest.mark.asyncio
@pytest.mark.parametrize("express_batch,is_passing", [("batch", True), ("earlier batch", False)])
async def test_an_express_pass_the_cycle_has_no_row_for_counts_only_in_that_cycle(
    lane_of, express_batch: str, is_passing: bool
) -> None:
    node = str(uuid4())
    harness = lane_of()
    publisher = harness.miner_service.spec_publisher
    await _publish_express(harness, _checked(node, True, run_id=8).model_copy(update={"job_batch_id": express_batch}))

    publisher.note_cycle_results("batch", {}, set())

    assert publisher.passing_executor_ids == ({node} if is_passing else set())
