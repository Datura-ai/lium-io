"""DAH-9226: which host with resumed reports gets an express check."""

import asyncio
import json
import logging
import time
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import pytest
from core.validator import Validator
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from datura.telemetry import Report
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from redis.asyncio import Redis
from services.host_report_events import HostReportsResumed, HostSilenceDetector, HostWentSilent
from services.node_check_locks import NodeOfMiner
from services.returned_host_recheck import RecheckDecision, ReturnedHostRecheck
from services.telemetry_registry import (
    LATEST_REPORT_TTL_SECONDS,
    TelemetryRegistry,
    latest_report_key,
)
from test_express_lane import (  # noqa: F401
    _Harness,
    _Neuron,
    _portal_executor,
    _rented_executor,
    job_files_root,
)
from test_incentive_flow import _run_sync_with_jobs
from test_telemetry_registry import TEST_ACL_HASH, checked_node, redis_socket, report  # noqa: F401

from core import validator as validator_module
from services import check_requests

pytest_plugins = ["fixtures.incentive_fixtures", "fixtures.rest_miner_fixtures"]

NODE = str(uuid4())
CARD = "GPU-1a9fa2e1-d41a-7606-ab4e-cb6d036b2e6b"
OTHER_CARD = "GPU-61f5868e-5e4c-157d-1727-6377b43dcc77"
NOTHING_RENTED = RentedExecutorsResponse(executors={})
DISK = {"free_bytes": 1, "free_inodes": 1, "read_only": False}


READY_GPU = {"count": 1, "incomplete": False, "devices": [{"uuid": CARD} | dict.fromkeys(
    ("vram_total_mib", "vram_used_mib", "utilization_pct", "temperature_c", "power_mw", "power_limit_w")
    + ("clock_mhz", "clocks_event_reasons")
)]}


def ready_report(**changes: object) -> Report:
    base = json.loads(report(0))
    ready = {"docker_info_ok": True, "root_disk": DISK, "docker_disk": DISK, "gpu": READY_GPU}
    base["observation"] = base["observation"] | ready | changes
    return Report.model_validate_json(json.dumps(base))


def resumed_after(silent_seconds: float, executor_id: str = NODE) -> HostReportsResumed:
    return HostReportsResumed(executor_id, silent_seconds)


class _Rule(ReturnedHostRecheck):
    """A rule that sees an idle, ready host that failed its last check, unless the test changes that."""

    def __init__(self) -> None:
        super().__init__(
            express_lane=Mock(find_listed_node=Mock(side_effect=lambda node: NodeOfMiner.of("miner-a", node))),
            spec_publisher=SimpleNamespace(passing_executor_ids=set()),
            wave_results=Mock(has_check=Mock(return_value=False)),
            telemetry_registry=Mock(get_latest_report=AsyncMock(return_value=ready_report())),
            redis_service=Mock(get_verified_job_info=AsyncMock(return_value={"uuids": CARD.lower()})),
            backend_client=Mock(get_rented_executors_now=AsyncMock(return_value=NOTHING_RENTED)),
        )

    def requested(self) -> list[str]:
        return [call.args[0] for call in self.express_lane.request_returned_host_check.call_args_list]


@pytest.fixture
def logged_decisions(caplog) -> Callable[[], list[tuple[str, RecheckDecision]]]:
    caplog.set_level(logging.INFO, logger="services.returned_host_recheck")
    return lambda: [
        (record.msg.extra["executor_uuid"], record.msg.extra["decision"])
        for record in caplog.records
        if str(record.msg) == "Host reports resumed"
    ]


@pytest.mark.asyncio
async def test_a_repaired_idle_host_gets_a_check(logged_decisions) -> None:
    rule = _Rule()

    await rule.handle([HostWentSilent(str(uuid4())), resumed_after(300)])

    assert rule.requested() == [NODE]
    assert logged_decisions() == [(NODE, RecheckDecision.REQUESTED)]


def short_silence(rule: _Rule) -> float:
    return 179


def no_finished_cycle(rule: _Rule) -> None:
    rule.spec_publisher.passing_executor_ids = None


def passing(rule: _Rule) -> None:
    rule.spec_publisher.passing_executor_ids = {NODE}


def requested_recently(rule: _Rule) -> None:
    rule._requested_at[NODE] = time.monotonic() - 29 * 60


def not_listed(rule: _Rule) -> None:
    rule.express_lane.find_listed_node.side_effect = lambda node: None


def checked_by_wave(rule: _Rule) -> None:
    rule.wave_results.has_check.return_value = True


def not_ready(rule: _Rule) -> None:
    rule.telemetry_registry.get_latest_report.return_value = None


def rentals_unknown(rule: _Rule) -> None:
    rule.backend_client.get_rented_executors_now.return_value = None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arrange",
    [
        short_silence,
        no_finished_cycle,
        passing,
        requested_recently,
        not_listed,
        checked_by_wave,
        not_ready,
        rentals_unknown,
    ],
)
async def test_a_host_that_needs_no_check_is_skipped_with_its_reason(logged_decisions, arrange) -> None:
    rule = _Rule()
    silent_seconds = arrange(rule) or 180

    await rule.handle([resumed_after(silent_seconds)])

    assert rule.requested() == []
    assert logged_decisions() == [(NODE, RecheckDecision(arrange.__name__))]


def nothing_else(rule: _Rule) -> None:
    pass


def rent(rule: _Rule) -> None:
    rule.backend_client.get_rented_executors_now.return_value = RentedExecutorsResponse(
        executors={NODE: _rented_executor()}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("arrange", [nothing_else, passing, no_finished_cycle, checked_by_wave])
async def test_a_rented_host_gets_a_check_whatever_its_last_one_said(logged_decisions, arrange) -> None:
    rule = _Rule()
    rent(rule)
    arrange(rule)

    await rule.handle([resumed_after(180)])

    assert rule.requested() == [NODE]
    assert logged_decisions() == [(NODE, RecheckDecision.REQUESTED)]


@pytest.mark.asyncio
@pytest.mark.parametrize("arrange", [short_silence, requested_recently, not_listed, not_ready])
async def test_a_rented_host_is_still_skipped_when_a_check_cannot_help(logged_decisions, arrange) -> None:
    rule = _Rule()
    rent(rule)
    silent_seconds = arrange(rule) or 180

    await rule.handle([resumed_after(silent_seconds)])

    assert rule.requested() == []
    assert logged_decisions() == [(NODE, RecheckDecision(arrange.__name__))]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "observed",
    [
        {"docker_info_ok": False},
        {"root_disk": DISK | {"read_only": True}},
        {"docker_disk": DISK | {"read_only": True}},
        {"docker_disk": None},
        {"gpu": None},
        {"gpu": {"count": 0, "incomplete": False, "devices": []}},
        {"gpu": READY_GPU | {"count": 2, "incomplete": True}},
    ],
    ids=["docker-down", "root-read-only", "docker-disk-read-only", "disk-unreadable", "no-gpu-reading", "no-cards", "a-card-unread"],
)
async def test_a_host_that_reports_a_fault_is_left_to_the_wave(logged_decisions, observed: dict) -> None:
    rule = _Rule()
    rule.telemetry_registry.get_latest_report.return_value = ready_report(**observed)

    await rule.handle([resumed_after(300)])

    assert logged_decisions() == [(NODE, RecheckDecision.NOT_READY)]


@pytest.mark.asyncio
@pytest.mark.parametrize("last_accepted", [{"uuids": OTHER_CARD}, {"uuids": f"{CARD},{OTHER_CARD}"}, {}])
async def test_a_host_with_other_cards_than_last_accepted_is_left_to_the_wave(logged_decisions, last_accepted) -> None:
    rule = _Rule()
    rule.redis_service.get_verified_job_info.return_value = last_accepted

    await rule.handle([resumed_after(300)])

    assert logged_decisions() == [(NODE, RecheckDecision.NOT_READY)]


@pytest.mark.asyncio
async def test_only_the_first_of_two_quick_returns_gets_a_check(logged_decisions) -> None:
    rule = _Rule()

    await rule.handle([resumed_after(300)])
    await rule.handle([resumed_after(300)])
    rule._requested_at[NODE] -= 30 * 60
    await rule.handle([resumed_after(300)])

    decisions = [decision for _, decision in logged_decisions()]
    assert decisions == [RecheckDecision.REQUESTED, RecheckDecision.REQUESTED_RECENTLY, RecheckDecision.REQUESTED]


@pytest.mark.asyncio
async def test_a_mass_return_costs_one_read_of_the_rentals() -> None:
    rule = _Rule()
    hosts = [str(uuid4()) for _ in range(65)]

    await rule.handle([resumed_after(300, host) for host in hosts])

    assert rule.requested() == hosts
    rule.backend_client.get_rented_executors_now.assert_awaited_once()


@pytest.mark.asyncio
async def test_one_unreadable_report_does_not_cost_the_other_hosts_their_checks(logged_decisions) -> None:
    rule = _Rule()
    hosts = [str(uuid4()) for _ in range(3)]
    rule.telemetry_registry.get_latest_report.side_effect = [ready_report(), ConnectionError("redis"), ready_report()]

    await rule.handle([resumed_after(300, host) for host in hosts])

    assert rule.requested() == [hosts[0], hosts[2]]
    assert (hosts[1], RecheckDecision.NOT_READY) in logged_decisions()


@pytest.mark.asyncio
async def test_the_rentals_are_not_read_when_no_host_needs_a_check() -> None:
    rule = _Rule()

    await rule.handle([resumed_after(100), HostWentSilent(NODE)])

    rule.backend_client.get_rented_executors_now.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("dry_run", [False, True])
async def test_only_a_live_validator_watches_the_host_reports(monkeypatch, dry_run: bool) -> None:
    monkeypatch.setattr(validator_module.settings, "DRY_RUN", dry_run)
    monkeypatch.setattr(validator_module, "SYNC_CYCLE", 0)
    monkeypatch.setattr(validator_module, "start_loop_sampler", lambda: asyncio.Event())
    validator = Validator()
    validator.initiate_services = AsyncMock()
    for name in ("express_lane", "rented_pod_watch", "host_report_watcher"):
        setattr(validator, name, Mock(run=AsyncMock()))

    async def sync() -> None:
        validator.should_exit = True

    validator.sync = sync

    await validator.start()
    await asyncio.sleep(0)

    assert validator.host_report_watcher.run.await_count == (0 if dry_run else 1)


@pytest.mark.asyncio
async def test_a_published_cycle_tells_which_nodes_passed(
    validator_with_mocks, create_neuron_info, create_job_result
) -> None:
    publisher = validator_with_mocks.miner_service.spec_publisher
    miner = create_neuron_info(uid=2, hotkey="miner")
    checked = create_job_result(executor_id=NODE)

    await _run_sync_with_jobs(validator_with_mocks, [miner], {"miner": [checked]})

    publisher.note_cycle_results.assert_called_once()
    _, publication, withheld_executor_ids = publisher.note_cycle_results.call_args.args
    assert [result.executor_info.uuid for result in publication["miner"]] == [NODE]
    assert withheld_executor_ids == set()


@pytest.mark.asyncio
async def test_a_host_that_returns_is_checked_and_its_request_is_answered(
    monkeypatch, wallet, redis_socket, caplog  # noqa: F811
) -> None:
    # reports in real Redis -> silence -> return -> express check -> the closed record of the request
    caplog.set_level(logging.INFO)
    neighbours = [str(uuid4()) for _ in range(9)]
    async with Redis(unix_socket_path=redis_socket) as redis:
        harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(NODE, 7 * 86400)]}, [_Neuron("miner-a")])
        harness.redis_service.redis = redis
        harness.lane.check_requests.redis_service = harness.redis_service
        harness.lane.backend_client.get_rented_executors_now = AsyncMock(return_value=NOTHING_RENTED)
        harness.miner_service.spec_publisher.passing_executor_ids = set()
        await harness.redis_service.mark_executors_validated([NODE])
        await harness.redis_service.set_verified_job_info("miner-a", NODE, {}, uuids=CARD)
        registry = TelemetryRegistry(redis)
        wave = [checked_node(Ed25519PrivateKey.generate().public_key(), executor=host) for host in (NODE, *neighbours)]
        await registry.publish({"miner-a": wave}, TEST_ACL_HASH)
        for host in (NODE, *neighbours):
            await registry.save_latest_report(UUID(host), ready_report().model_dump_json().encode())
        await harness.tick_and_settle()
        rule = ReturnedHostRecheck(
            express_lane=harness.lane,
            spec_publisher=harness.miner_service.spec_publisher,
            wave_results=harness.miner_service.wave_results,
            telemetry_registry=registry,
            redis_service=harness.redis_service,
            backend_client=harness.lane.backend_client,
        )
        detector = HostSilenceDetector()

        async def read_reports() -> list:
            return detector.advance(await registry.get_last_report_times(), time.monotonic())

        await redis.expire(latest_report_key(NODE), LATEST_REPORT_TTL_SECONDS - 300)
        assert await read_reports() == [HostWentSilent(NODE)]
        await registry.save_latest_report(UUID(NODE), ready_report().model_dump_json().encode())
        [resumed] = await read_reports()
        assert resumed.silent_seconds == pytest.approx(300, abs=2)
        await rule.handle([resumed])
        assert await harness.tick_and_settle() == 1
        await asyncio.gather(*check_requests.background_writes)

    [closed] = [record.msg.extra for record in caplog.records if str(record.msg) == check_requests.CHECK_REQUEST_CLOSED]
    assert (closed["executor_uuid"], closed["reason"], closed["answered_by"]) == (NODE, "host_returned", "express")
    assert closed["passed"] is True
