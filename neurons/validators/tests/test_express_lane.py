"""DAH-2958: the express lane verifies never-validated executors ahead of the 15-min cycle.

Kept cases (DAH-4027 cut the rest): a never-validated executor is verified alone and published
spec-only (no incentive); a verification without its job files is never published as the node's
verdict; the portal auth blob is what signature_auth_miner verifies. The helpers are also
imported by test_rented_executor_not_listed.py.
"""

import asyncio
import json
import logging
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import bittensor
import core.express_lane as express_lane
import pytest
import services.file_encrypt_service as file_encrypt_service
from clients.validator_portal_api import PortalExecutor, ValidatorPortalAPI, portal_miner_auth_blob
from core.express_lane import (
    EXPRESS_FAILED_EVENT,
    EXPRESS_PUBLISHED_EVENT,
    MAX_ATTEMPTS,
    SESSION_LOST_MAX_RUNS,
    CycleInputs,
    ExpressLane,
    _LaneOwnedNodes,
    _Pending,
)
from core.wave_node_results import RecheckVerdicts, WaveNodeResults
from fakeredis.aioredis import FakeRedis
from fixtures.rest_miner_fixtures import VALIDATOR_HOTKEY
from fixtures.rest_miner_fixtures import executor_info as _executor_info
from payload_models.payloads import MinerJobEnryptedFiles, MinerJobRequestPayload
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse
from services.machine_spec_publisher import MachineSpecPublisher
from clients.miner_rest import MinerRestClient
from services.miner_service import MinerService
from services.node_check_locks import NodeCheckLocks, NodeOfMiner
from services.redis_service import EXPRESS_REDIS_SLOT, RedisService, _CommandLock
from services.task.availability import RunningOutageTally
from services.task.messages import PortCountMessages
from services.task.models import JobResult

pytest_plugins = ["fixtures.incentive_fixtures", "fixtures.rest_miner_fixtures"]

# The first cycle since start began an hour ago; the test executors register after it.
FLEET_KNOWN_SINCE = datetime.now(UTC) - timedelta(hours=1)
# Two consecutive cycles' job_batch_id (block time at the cycle's job block, as Validator.sync()
# derives it); the backend parses it into the prod_executors row's time.
CYCLE_BATCH_ID = "2026-09-22 19:01:12"


@dataclass
class _AxonInfo:
    ip: str = "192.0.2.10"
    port: int = 8091
    is_serving: bool = True


@dataclass
class _Neuron:
    hotkey: str
    coldkey: str = "miner-coldkey"
    axon_info: _AxonInfo = field(default_factory=_AxonInfo)


def _job_result(
    executor_id: str, score: float = 1.0, job_batch_id: str = "2026-09-06 16:40:00"
) -> JobResult:
    return JobResult(
        spec={"gpu": {"count": 1}},
        executor_info=_executor_info(executor_id),
        score=score,
        job_score=score,
        job_batch_id=job_batch_id,
        log_status="info",
        log_text="Validation task completed",
        gpu_model="NVIDIA H100 80GB HBM3",
        gpu_count=1,
    )


def _portal_executor(
    executor_id: str,
    registered_seconds_ago: float | None = 40.0,
    validator: str = VALIDATOR_HOTKEY,
):
    return PortalExecutor(
        id=executor_id,
        validator_hotkey=validator,
        created_at=(
            datetime.now(UTC) - timedelta(seconds=registered_seconds_ago)
            if registered_seconds_ago is not None
            else None
        ),
    )


@pytest.fixture(autouse=True)
def job_files_root(tmp_path, monkeypatch):
    """Every cycle-* directory a test makes lands under pytest's tmp_path (the lane launches only
    on a directory that exists, so the inputs name real ones)."""
    monkeypatch.setattr(file_encrypt_service, "JOB_FILES_ROOT", tmp_path)
    return tmp_path


def _cycle_inputs(
    tmp_directory: str | None = None, job_batch_id: str = CYCLE_BATCH_ID
) -> CycleInputs:
    if tmp_directory is None:
        tmp_directory = tempfile.mkdtemp(prefix="cycle-", dir=file_encrypt_service.JOB_FILES_ROOT)
    return CycleInputs(
        encrypted_files=MinerJobEnryptedFiles(
            encrypt_key="k",
            all_keys={},
            tmp_directory=tmp_directory,
            machine_scrape_file_name="scrape",
            machine_scrape_source="",
        ),
        default_image_digests={},
        executor_image_snapshot=None,
        job_batch_id=job_batch_id,
        fleet_known_since=FLEET_KNOWN_SINCE,
    )


def _redis_service() -> RedisService:
    service = RedisService.__new__(RedisService)
    service.redis = FakeRedis()
    service.lock = asyncio.Lock()
    return service


@pytest.fixture
def miner_task_result():
    return _job_result


def _payload() -> MinerJobRequestPayload:
    return MinerJobRequestPayload(
        job_batch_id="2026-09-06 16:40:00",
        miner_hotkey="miner-a",
        miner_coldkey="miner-coldkey",
        miner_address="192.0.2.10",
        miner_port=8091,
    )


async def _request(service: MinerService, **kwargs):
    return await service.request_job_to_miner(
        payload=_payload(),
        encrypted_files=_cycle_inputs().encrypted_files,
        rented_data=RentedExecutorsResponse(executors={}),
        default_docker_image_digests={},
        **kwargs,
    )


# --- MinerService: what the miner is asked for, and who holds an executor -----------------


@pytest.mark.asyncio
async def test_the_cycle_asks_for_every_executor(rest_miner_service):
    first, second = str(uuid4()), str(uuid4())
    rest_miner_service.miner_returns(first, second)

    wave_results = WaveNodeResults("2026-09-06 16:40:00", None, lambda node: None)

    job = await _request(rest_miner_service, wave_results=wave_results)

    submit = dict(rest_miner_service.rest_calls)["ssh-pubkey-submit"]
    assert submit["executor_id"] is None
    assert {r.executor_info.uuid for r in job["results"]} == {first, second}
    # each check ended, so the node is free again, and the wave remembers it checked it
    assert rest_miner_service.locks.owner_of(first) is None and rest_miner_service.locks.owner_of(second) is None
    assert all(wave_results.was_checked_by_wave("miner-a", node) for node in (first, second))


@pytest.mark.asyncio
async def test_the_wave_leaves_a_node_the_express_lane_has_queued_to_it(rest_miner_service):
    """DAH-5601: queued, not yet running (per-miner cap, retry wait), the node still goes express:
    in the wave it waited its turn and ran the full check, 7-15 min from add to listed."""
    queued, known = str(uuid4()), str(uuid4())
    rest_miner_service.miner_returns(queued, known)
    rest_miner_service.express_queued = {queued: object()}

    job = await _request(rest_miner_service)

    assert {r.executor_info.uuid for r in job["results"]} == {known}
    assert rest_miner_service.locks.owner_of(queued) is None



def _queued(executor_id: str, failed_runs: int = 0, not_before: float = 0.0) -> _Pending:
    return _Pending(
        executor=_portal_executor(executor_id),
        miner_hotkey="miner-a",
        first_seen_at=datetime.now(UTC),
        failed_runs=failed_runs,
        not_before=not_before,
    )


@pytest.mark.asyncio
async def test_the_wave_takes_a_node_whose_failed_first_pass_retry_is_due(rest_miner_service):
    """DAH-6185: the lane launches nothing for a miner the wave has not listed, and each cycle
    start marks every miner so; leaving a due retry to the lane could starve it cycle after
    cycle. The wave runs it; a retry not due yet, or a node never run, stays the lane's."""
    due, waiting, never_run = str(uuid4()), str(uuid4()), str(uuid4())
    rest_miner_service.miner_returns(due, waiting, never_run)
    rest_miner_service.express_queued = _LaneOwnedNodes(
        {
            due: _queued(due, failed_runs=1, not_before=time.monotonic() - 1),
            waiting: _queued(waiting, failed_runs=1, not_before=time.monotonic() + 60),
            never_run: _queued(never_run),
        }
    )

    job = await _request(rest_miner_service)

    assert {r.executor_info.uuid for r in job["results"]} == {due}
    assert set(rest_miner_service.express_queued) == {waiting, never_run}


# --- ExpressLane: discovery, caps, publish, retries -----------------------------------------


class _Harness:
    def __init__(
        self,
        monkeypatch,
        snapshot: dict[str, list[PortalExecutor]],
        miners: list[_Neuron],
        miner_service: MinerService | None = None,
    ):
        from core.config import settings

        self.settings = settings
        self.redis_service = _redis_service()
        if miner_service is None:
            miner_service = MinerService.__new__(MinerService)
            miner_service.spec_publisher = MachineSpecPublisher(AsyncMock())
            miner_service.locks = NodeCheckLocks()
            miner_service.recheck_verdicts = RecheckVerdicts(lambda job_batch_id, node: None)
            miner_service.roce_or_efa_host_executor_ids = set()
            miner_service.outage_tally = None
            miner_service.miners_awaiting_wave_list = {}
            miner_service.express_queued = frozenset()
            miner_service.spec_publisher.express_published = {}
            miner_service.spec_publisher.express_published_miner = {}
            miner_service.spec_publisher.express_passed_at = {}
        self.miner_service = miner_service
        # the real publish over a mocked Redis: it records an express pass once the spec went out
        self.miner_service.spec_publisher.publish_machine_specs = AsyncMock(
            wraps=self.miner_service.spec_publisher.publish_machine_specs
        )
        # A self-hosted miner that does not answer its executor list (the portal-snapshot cases).
        self.miner_service.list_executor_ids = AsyncMock(return_value=None)
        self.release = asyncio.Event()
        self.release.set()

        async def request_job_to_miner(payload, executor_id, express_lease, **_):
            await self.release.wait()
            job = self.job_for(payload, executor_id)
            for result in (job or {}).get("results", []):
                result.run_id = express_lease.run_id  # MinerService.run stamps the lease's run on its result
            return job

        self.miner_service.request_job_to_miner = AsyncMock(side_effect=request_job_to_miner)
        # The pipeline copies the payload's job_batch_id into every JobResult (ResultHandler).
        self.job_for = lambda payload, executor_id: {
            "miner_hotkey": payload.miner_hotkey,
            "miner_coldkey": payload.miner_coldkey,
            "results": [_job_result(executor_id, job_batch_id=payload.job_batch_id)],
        }
        self.portal_api = Mock(get_all_executors=AsyncMock(return_value=snapshot))
        # the tick starts the module's one shared owner read (start_owner_hotkeys_read), which calls this
        monkeypatch.setattr(ValidatorPortalAPI, "refresh_owner_hotkeys", AsyncMock(return_value=True))
        self.inputs: CycleInputs | None = _cycle_inputs()
        self.lane = ExpressLane(
            miner_service=self.miner_service,
            redis_service=self.redis_service,
            backend_client=Mock(
                get_all_rented_executors=AsyncMock(return_value=RentedExecutorsResponse(executors={}))
            ),
            subtensor_client=Mock(
                get_miners=AsyncMock(return_value=miners),
                hotkeys_routed_via_central_miner=frozenset(),
            ),
            cycle_inputs=lambda: self.inputs,
            portal_api=self.portal_api,
        )

    async def tick_and_settle(self) -> int:
        launched = await self.lane.tick()
        if self.lane._listing is not None:
            await self.lane._listing
        if self.lane._tasks:
            await asyncio.gather(*self.lane._tasks)
        return launched


@pytest.mark.asyncio
async def test_a_stalled_owner_hotkeys_read_never_holds_discovery(monkeypatch, wallet):
    """DAH-6740 review: the owner-set read runs beside the tick; while it hangs, ticks still read the snapshot and do
    not start a second read."""
    harness = _Harness(monkeypatch, {"miner-a": []}, [_Neuron("miner-a")])
    stalled = asyncio.Event()
    read = AsyncMock(side_effect=stalled.wait)
    monkeypatch.setattr(ValidatorPortalAPI, "refresh_owner_hotkeys", read)

    await asyncio.wait_for(harness.lane.tick(), timeout=5)
    await asyncio.wait_for(harness.lane.tick(), timeout=5)

    assert harness.portal_api.get_all_executors.await_count == 2
    await asyncio.sleep(0)  # the shared read is a task: let it start
    assert read.call_count == 1
    stalled.set()
    await harness.lane._owner_refresh


@pytest.mark.asyncio
async def test_nothing_runs_before_the_first_cycle_has_started(monkeypatch, wallet):
    new_node = str(uuid4())
    harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(new_node)]}, [_Neuron("miner-a")])
    harness.inputs = None  # Validator.express_lane_cycle_inputs returns None until the first cycle starts

    assert await harness.tick_and_settle() == 0
    harness.portal_api.get_all_executors.assert_not_awaited()
    harness.miner_service.request_job_to_miner.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_never_validated_executor_is_verified_alone_and_published_spec_only(
    monkeypatch, wallet, caplog
):
    new_node = str(uuid4())
    harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(new_node, registered_seconds_ago=40)]}, [_Neuron("miner-a")])

    with caplog.at_level(logging.INFO):
        assert await harness.tick_and_settle() == 1

    request = harness.miner_service.request_job_to_miner.await_args.kwargs
    assert request["executor_id"] == new_node
    assert request["first_pass"] is True  # never scored: the DAH-3011 fast path may apply
    assert (request["payload"].miner_hotkey, request["payload"].miner_address, request["payload"].miner_port) == (
        "miner-a", "192.0.2.10", 8091
    )
    assert request["encrypted_files"] is harness.inputs.encrypted_files

    (results, miner_hotkey, miner_coldkey), _ = harness.miner_service.spec_publisher.publish_machine_specs.await_args
    assert (miner_hotkey, miner_coldkey) == ("miner-a", "miner-coldkey")
    assert [r.executor_info.uuid for r in results] == [new_node]
    # spec-only: no incentive and no scored_at, so the backend writes no ledger row
    assert results[0].incentive is None and results[0].scored_at is None
    assert results[0].incentive_source == "unknown"
    assert await harness.redis_service.get_validated_executors() == {new_node}
    assert harness.miner_service.locks.recheck_leases() == []

    published = [r for r in caplog.records if r.getMessage() == EXPRESS_PUBLISHED_EVENT]
    assert len(published) == 1
    extra = published[0].msg.extra
    assert extra["executor_uuid"] == new_node and extra["outcome"] == "passed" and extra["attempt"] == 1
    assert 40 <= extra["registration_to_publish_s"] < 60
    assert extra["first_seen_to_publish_s"] >= 0 and extra["verification_s"] >= 0


@pytest.mark.asyncio
async def test_a_published_express_result_is_recorded_under_the_cycles_job_batch_id(monkeypatch, wallet):
    """A rented node, 13 Nov: the lane published its pass under the cycle's id, the cycle had no result
    of its own for it and published an observations-only EXECUTOR_RESULT_MISSING under the same id 2.5 min
    later, which billing read as the host down. The cycle reads this record into its reported set."""
    new_node = str(uuid4())
    harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(new_node.upper())]}, [_Neuron("miner-a")])

    assert await harness.tick_and_settle() == 1

    assert harness.miner_service.spec_publisher.express_published == {new_node: harness.inputs.job_batch_id}


@pytest.mark.asyncio
async def test_a_failed_or_lost_express_run_is_not_recorded_under_the_cycles_job_batch_id(monkeypatch, wallet):
    """Review 4558671509: failed and session-lost runs carry no pod check, so the cycle's result-missing
    fallback must still publish for them, or billing never sees a silent pod and keeps charging."""
    new_node = str(uuid4())
    harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(new_node)]}, [_Neuron("miner-a")])

    def failed(payload, executor_id):
        return {"miner_hotkey": "miner-a", "miner_coldkey": "c", "results": [_job_result(executor_id, score=0.0)]}

    harness.job_for = failed
    assert await harness.tick_and_settle() == 1
    harness.miner_service.spec_publisher.publish_machine_specs.assert_awaited()
    assert harness.miner_service.spec_publisher.express_published == {}

    def lost(payload, executor_id):
        result = _job_result(executor_id, score=0.0)
        result.session_lost_in_port_check = True
        result.availability_errors = [{"reason_code": "GPU_MEMORY_HEALTH_FAILED"}]
        return {"miner_hotkey": "miner-a", "miner_coldkey": "c", "results": [result]}

    harness.miner_service.spec_publisher.publish_machine_specs.reset_mock()
    harness.job_for = lost
    harness.lane._pending[new_node].not_before = 0.0
    assert await harness.tick_and_settle() == 1
    harness.miner_service.spec_publisher.publish_machine_specs.assert_awaited()
    assert harness.miner_service.spec_publisher.express_published == {}


@pytest.mark.asyncio
async def test_a_failed_or_lost_recheck_after_a_pass_drops_the_cycles_record(monkeypatch, wallet):
    """Review 4558893416: a pass recorded earlier in the same batch must not keep the cycle's
    result-missing fallback off once a later run of that node fails or loses its session."""
    new_node = str(uuid4())
    harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(new_node)]}, [_Neuron("miner-a")])

    def failed(payload, executor_id):
        return {"miner_hotkey": "miner-a", "miner_coldkey": "c", "results": [_job_result(executor_id, score=0.0)]}

    harness.miner_service.spec_publisher.express_published[new_node] = harness.inputs.job_batch_id
    harness.job_for = failed
    assert await harness.tick_and_settle() == 1
    assert harness.miner_service.spec_publisher.express_published == {}

    def lost(payload, executor_id):
        result = _job_result(executor_id, score=0.0)
        result.session_lost_in_port_check = True
        return {"miner_hotkey": "miner-a", "miner_coldkey": "c", "results": [result]}

    harness.miner_service.spec_publisher.express_published[new_node] = harness.inputs.job_batch_id
    harness.job_for = lost
    harness.lane._pending[new_node].not_before = 0.0
    assert await harness.tick_and_settle() == 1
    assert harness.miner_service.spec_publisher.express_published == {}


@pytest.mark.asyncio
async def test_a_restart_keeps_the_first_sighting_from_redis(monkeypatch, wallet, caplog):
    """Regression: first_seen_at lived in memory only, so every validator rollout re-stamped it and
    the logged discovery wait (registration to first sighting) grew by the whole restart."""
    new_node = str(uuid4())
    snapshot = {"miner-a": [_portal_executor(new_node, registered_seconds_ago=40)]}
    before = _Harness(monkeypatch, snapshot, [_Neuron("miner-a")])
    before.release.clear()  # the first process is cut off mid-run, before it publishes
    assert await before.lane.tick() == 1
    first_seen = before.lane._pending[new_node].first_seen_at
    for task in before.lane._tasks:
        task.cancel()
    await asyncio.gather(*before.lane._tasks, return_exceptions=True)

    after = _Harness(monkeypatch, snapshot, [_Neuron("miner-a")])
    after.redis_service = before.redis_service  # the same Redis outlives the pod
    after.lane.redis_service = before.redis_service
    with caplog.at_level(logging.INFO):
        assert await after.tick_and_settle() == 1

    assert after.lane._pending.get(new_node) is None
    published = [r for r in caplog.records if r.getMessage() == EXPRESS_PUBLISHED_EVENT]
    assert published[0].msg.extra["first_seen_at"] == first_seen.isoformat()


# --- Self-hosted miners: their new nodes are not in the portal snapshot --------------------


@pytest.mark.asyncio
async def test_a_self_hosted_miners_new_executor_is_found_by_asking_the_miner(monkeypatch, wallet):
    """A self-hosted miner's node reaches the portal snapshot only after its first publish, so the
    lane asks the miner for its list. What the first answer lists is the cycle's (like a node
    registered before fleet_known_since); a node that appears later is verified ahead of the wave."""
    old, new = str(uuid4()), str(uuid4())
    harness = _Harness(monkeypatch, {}, [_Neuron("miner-self")])
    harness.miner_service.list_executor_ids = AsyncMock(return_value=[old])

    assert await harness.tick_and_settle() == 0
    harness.miner_service.list_executor_ids.return_value = [old, new]
    harness.lane._next_self_hosted_listing = 0.0
    assert await harness.tick_and_settle() == 0  # the listing lands after this tick's selection
    assert await harness.tick_and_settle() == 1

    request = harness.miner_service.request_job_to_miner.await_args.kwargs
    assert request["executor_id"] == new and request["payload"].miner_hotkey == "miner-self"
    assert await harness.redis_service.get_validated_executors() == {new}


@pytest.mark.asyncio
async def test_the_self_hosted_listing_cannot_hammer_miners(monkeypatch, wallet):
    """Only serving miners off the central miner are asked, once per listing interval, and one that
    did not answer is skipped for the backoff."""
    miners = [
        _Neuron("miner-self"),
        _Neuron("miner-central"),
        _Neuron("miner-off", axon_info=_AxonInfo(ip="0.0.0.0", is_serving=False)),
        _Neuron("miner-down"),
    ]
    harness = _Harness(monkeypatch, {}, miners)
    harness.lane.subtensor_client.hotkeys_routed_via_central_miner = frozenset({"miner-central"})
    harness.miner_service.list_executor_ids = AsyncMock(
        side_effect=lambda miner: None if miner.hotkey == "miner-down" else []
    )

    def asked():
        hotkeys = sorted(
            c.args[0].hotkey for c in harness.miner_service.list_executor_ids.await_args_list
        )
        harness.miner_service.list_executor_ids.reset_mock()
        return hotkeys

    await harness.tick_and_settle()
    assert asked() == ["miner-down", "miner-self"]
    await harness.tick_and_settle()
    assert asked() == []  # not due yet
    harness.lane._next_self_hosted_listing = 0.0
    await harness.tick_and_settle()
    assert asked() == ["miner-self"]  # miner-down is backed off


@pytest.mark.asyncio
async def test_a_miner_that_missed_one_listing_is_asked_again_a_minute_later(monkeypatch, wallet):
    """One timeout is not a down miner: it is skipped for SELF_HOSTED_LIST_SECONDS, and the skip
    doubles only while it keeps failing, up to the failure backoff. An answer resets it."""
    harness = _Harness(monkeypatch, {}, [_Neuron("miner-flaky")])
    answers = [None, None, None, None, None, None, [], None]
    harness.miner_service.list_executor_ids = AsyncMock(side_effect=answers)

    skips = []
    for _ in answers:
        harness.lane._next_self_hosted_listing = 0.0
        harness.lane._self_hosted_backoff.pop("miner-flaky", None)
        await harness.tick_and_settle()
        until = harness.lane._self_hosted_backoff.get("miner-flaky")
        skips.append(None if until is None else round(until - time.monotonic(), -1))
    assert skips == [60, 120, 240, 480, 600, 600, None, 60]


@pytest.mark.asyncio
async def test_a_miners_executor_list_is_its_executors_route(wallet):
    """POST /executors on the miner (a DB read; installs no key): the signed headers bound to the miner,
    plus the legacy signature over our own hotkey (DAH-6430). No answer is None, never an exception."""
    executor_id = str(uuid4())
    service = MinerService.__new__(MinerService)
    service.rest = MinerRestClient()
    service.spec_publisher = MachineSpecPublisher(AsyncMock())
    service.rest.request = AsyncMock(
        return_value=(
            200,
            {
                "validator_hotkey": VALIDATOR_HOTKEY,
                "executors": [{"uuid": executor_id, "address": "198.51.100.7", "port": 8001}],
            },
        )
    )

    assert await service.list_executor_ids(_Neuron("miner-self")) == [executor_id]
    call = service.rest.request.await_args.kwargs
    assert (call["method"], call["url"]) == ("POST", "http://192.0.2.10:8091/executors")
    assert call["json_data"] == {"signature": "0x010203", "validator_hotkey": VALIDATOR_HOTKEY}
    assert call["timeout"] <= 10
    wallet.sign.assert_any_call(VALIDATOR_HOTKEY)
    assert call["headers"]["X-Miner-Hotkey"] == "miner-self"
    assert call["headers"]["X-Validator-Hotkey"] == VALIDATOR_HOTKEY

    service.rest.request = AsyncMock(return_value=(404, {"detail": "Not Found"}))
    assert await service.list_executor_ids(_Neuron("miner-self")) is None
    service.rest.request = AsyncMock(side_effect=asyncio.TimeoutError)
    assert await service.list_executor_ids(_Neuron("miner-self")) is None


# --- job_batch_id: the prod_executors row's time ---------------------------------------------


@pytest.mark.asyncio
async def test_every_miner_is_asked_under_the_cycles_block_time_id(
    validator_with_mocks, create_neuron_info
):
    """Every miner is asked under the id the cycle derives from the job block. The last line
    guards the wiring the lane reads: the inputs carry that same id."""
    validator = validator_with_mocks
    validator.subtensor_client.get_miners = AsyncMock(
        return_value=[create_neuron_info(1, "miner-a"), create_neuron_info(2, "miner-b")]
    )
    validator.subtensor_client.get_time_from_block = AsyncMock(return_value=CYCLE_BATCH_ID)

    async def no_results(payload, **_):
        return {"miner_hotkey": payload.miner_hotkey, "miner_coldkey": "c", "results": []}

    validator.miner_service.request_job_to_miner = AsyncMock(side_effect=no_results)
    with (
        patch("core.validator.fetch_default_image_digests", new=AsyncMock(return_value={})),
        patch("core.wave_rollout.fetch_executor_image_digest", new=AsyncMock(return_value=None)),
    ):
        await validator.sync()

    asked = {
        c.kwargs["payload"].miner_hotkey: c.kwargs["payload"].job_batch_id
        for c in validator.miner_service.request_job_to_miner.await_args_list
    }
    assert asked == {"miner-a": CYCLE_BATCH_ID, "miner-b": CYCLE_BATCH_ID}
    assert validator.cycle_inputs.job_batch_id == CYCLE_BATCH_ID
    validator.miner_service.start_awaiting_wave_lists.assert_called_once_with(
        CYCLE_BATCH_ID, ["miner-a", "miner-b"]
    )


@pytest.mark.asyncio
async def test_a_result_produced_after_the_job_files_vanished_is_not_the_nodes_verdict(
    monkeypatch, wallet, caplog
):
    """The hold keeps the directory across cycles; if it is removed anyway while the verification
    runs, the pipeline's failure is the validator's. Nothing is published, the executor is not
    marked validated, the attempt is not counted, and the lane retries after the backoff."""
    new_node = str(uuid4())
    harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(new_node)]}, [_Neuron("miner-a")])
    directory = harness.inputs.encrypted_files.tmp_directory

    def failed_job(payload, executor_id, **_):
        return {"miner_hotkey": "miner-a", "miner_coldkey": "c", "results": [_job_result(executor_id, score=0.0)]}

    async def request_job_to_miner(payload, executor_id, **_):
        shutil.rmtree(directory)  # the upload finds no files; the pipeline scores the node 0
        return failed_job(payload, executor_id)

    harness.miner_service.request_job_to_miner = AsyncMock(side_effect=request_job_to_miner)

    with caplog.at_level(logging.INFO):
        assert await harness.tick_and_settle() == 1

    harness.miner_service.spec_publisher.publish_machine_specs.assert_not_awaited()
    assert await harness.redis_service.get_validated_executors() == set()
    assert harness.lane.directories_in_use() == set()
    assert harness.miner_service.locks.recheck_leases() == []
    pending = harness.lane._pending[new_node]
    assert pending.attempts == 0 and pending.not_before > 0
    assert "[express] Job files were removed during the verification, result discarded" in caplog.text
    assert not [r for r in caplog.records if r.getMessage() == EXPRESS_PUBLISHED_EVENT]

    # negative control — the same 0 score with the files in place is the node's verdict
    harness.inputs = _cycle_inputs()
    harness.miner_service.request_job_to_miner = AsyncMock(side_effect=failed_job)
    pending.not_before = 0.0
    assert await harness.tick_and_settle() == 1
    harness.miner_service.spec_publisher.publish_machine_specs.assert_awaited_once()
    assert harness.lane._pending[new_node].failed_runs == 1



@pytest.mark.asyncio
async def test_a_failed_first_pass_is_the_waves_once_its_retry_is_due(monkeypatch, wallet):
    """DAH-6185: after a failed first pass the node stays queued to the lane until its retry is
    due; from then a wave that lists its miner takes it (the lane may still be waiting for that
    list), so the retry is never starved."""
    new_node = str(uuid4())
    harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(new_node)]}, [_Neuron("miner-a")])
    monkeypatch.setattr(harness.settings, "EXPRESS_LANE_FAILED_FIRST_PASS_RETRY_ENABLED", True)

    def failed_job(payload, executor_id, **_):
        results = [_job_result(executor_id, score=0.0)]
        return {"miner_hotkey": "miner-a", "miner_coldkey": "c", "results": results}

    harness.miner_service.request_job_to_miner = AsyncMock(side_effect=failed_job)
    assert await harness.tick_and_settle() == 1
    assert harness.lane._pending[new_node].failed_runs == 1
    assert new_node in harness.miner_service.express_queued  # retry not due: the lane's

    harness.lane._pending[new_node].not_before = time.monotonic() - 1
    assert new_node not in harness.miner_service.express_queued  # due: the wave's


@pytest.mark.asyncio
async def test_a_restart_queues_a_recently_added_unvalidated_node_again(monkeypatch, wallet):
    """A restart drops the queue and kills an express check in flight. The new process's first
    cycle starts after the node registered; the node still goes express, queued before the wave
    asks its miner, while a long-known node stays the cycle's."""
    cut_off, long_known = str(uuid4()), str(uuid4())
    snapshot = {
        "miner-a": [
            _portal_executor(cut_off, registered_seconds_ago=180),
            _portal_executor(long_known, registered_seconds_ago=7200),
        ]
    }
    harness = _Harness(monkeypatch, snapshot, [_Neuron("miner-a")])  # a fresh service instance
    harness.inputs.fleet_known_since = datetime.now(UTC)  # the first cycle since start began now
    harness.miner_service.miners_awaiting_wave_list = {"miner-a": CYCLE_BATCH_ID}

    assert await harness.tick_and_settle() == 0  # Validator.sync()'s pass before the wave asks
    assert set(harness.miner_service.express_queued) == {cut_off}

    harness.miner_service.miners_awaiting_wave_list = {}  # the wave has the miner's list
    assert await harness.tick_and_settle() == 1
    assert harness.miner_service.request_job_to_miner.await_args.kwargs["executor_id"] == cut_off
    assert await harness.redis_service.get_validated_executors() == {cut_off}


@pytest.mark.asyncio
async def test_a_failed_first_pass_logs_as_failed(monkeypatch, wallet, caplog):
    new_node = str(uuid4())
    harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(new_node)]}, [_Neuron("miner-a")])
    harness.job_for = lambda payload, executor_id: {
        "miner_hotkey": "miner-a",
        "miner_coldkey": "c",
        "results": [_job_result(executor_id, score=0.0)],
    }

    with caplog.at_level(logging.INFO):
        assert await harness.tick_and_settle() == 1

    harness.miner_service.spec_publisher.publish_machine_specs.assert_awaited_once()
    assert not [r for r in caplog.records if r.getMessage() == EXPRESS_PUBLISHED_EVENT]
    (failed,) = [r for r in caplog.records if r.getMessage() == EXPRESS_FAILED_EVENT]
    assert failed.msg.extra["outcome"] == "failed"


@pytest.mark.asyncio
async def test_a_session_lost_in_the_port_check_is_retried_not_a_failed_first_pass(monkeypatch, wallet):
    """The validator's own session closed in the port check: no verdict. Its findings go out, the run is
    retried as a deferral and never spends a failed first pass or marks the node validated."""
    new_node = str(uuid4())
    harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(new_node)]}, [_Neuron("miner-a")])
    finding = {"reason_code": "GPU_MEMORY_HEALTH_FAILED"}

    def lost(payload, executor_id, findings):
        result = _job_result(executor_id, score=0.0)
        result.session_lost_in_port_check = True
        result.availability_errors = findings
        return {"miner_hotkey": "miner-a", "miner_coldkey": "c", "results": [result]}

    harness.job_for = lambda payload, executor_id: lost(payload, executor_id, [finding])
    assert await harness.tick_and_settle() == 1
    (results, *_), _ = harness.miner_service.spec_publisher.publish_machine_specs.await_args
    assert results[0].availability_errors == [finding]
    pending = harness.lane._pending[new_node]
    assert (pending.failed_runs, pending.attempts) == (0, 0) and pending.not_before > 0
    assert await harness.redis_service.get_validated_executors() == set()

    # no finding: nothing is published
    harness.miner_service.spec_publisher.publish_machine_specs.reset_mock()
    harness.job_for = lambda payload, executor_id: lost(payload, executor_id, None)
    pending.not_before = 0.0
    assert await harness.tick_and_settle() == 1
    harness.miner_service.spec_publisher.publish_machine_specs.assert_not_awaited()
    assert (pending.failed_runs, pending.attempts, pending.lost_sessions) == (0, 0, 2)

    # review 4482976707: no finding but a container the stale cleanup reaped: its state is published
    from protocol.vc_protocol.validator_requests import ContainerState, PodContainerState

    reaped = PodContainerState(pod_id="orphan-1", container_state=ContainerState.REAPED, observed_at=datetime.now(UTC))

    def lost_with_reaped(payload, executor_id):
        job = lost(payload, executor_id, None)
        job["results"][0].pod_states = [reaped]
        return job

    harness.job_for = lost_with_reaped
    pending.not_before = 0.0
    assert await harness.tick_and_settle() == 1
    (results, *_), _ = harness.miner_service.spec_publisher.publish_machine_specs.await_args
    assert results[0].pod_states == [reaped]
    harness.miner_service.spec_publisher.publish_machine_specs.reset_mock()
    harness.job_for = lambda payload, executor_id: lost(payload, executor_id, None)

    # more lost sessions than MAX_ATTEMPTS keep the node queued, up to SESSION_LOST_MAX_RUNS
    for _ in range(SESSION_LOST_MAX_RUNS - 4):
        pending.not_before = 0.0
        assert await harness.tick_and_settle() == 1
    assert harness.lane._pending[new_node] is pending and pending.attempts == 0
    pending.not_before = 0.0
    assert await harness.tick_and_settle() == 1
    assert new_node not in harness.lane._pending and new_node in harness.lane._left_to_cycle


@pytest.mark.asyncio
@pytest.mark.parametrize("check", ["rental", "verifyx", "rented", "created"])
async def test_a_rental_probe_the_task_had_no_time_for_is_no_failed_first_pass(monkeypatch, wallet, check):
    """DAH-5933: the validator's budget left the rental probe (or VerifyX) no time, or the backend found the node
    rented during the check (review 4656859541): the scored cycle has no verdict for it, so nothing is published, the
    node is not validated, and it is asked again as a deferral until MAX_ATTEMPTS leaves it to the cycle."""
    from services.task.messages import RentalVerificationMessages, TenantEnforcementMessages, VerifyXMessages

    no_time_reason = {
        "rental": RentalVerificationMessages.NO_TASK_TIME.reason,
        "verifyx": VerifyXMessages.NO_TASK_TIME.reason,
        "rented": RentalVerificationMessages.RENTED_SINCE_THE_SNAPSHOT.reason,
        # DAH-5750: a renter's create the run stopped for is deferred the same way
        "created": TenantEnforcementMessages.RENTED_SINCE_CYCLE_START.reason,
    }[check]

    new_node = str(uuid4())
    harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(new_node)]}, [_Neuron("miner-a")])

    def no_time(payload, executor_id):
        result = _job_result(executor_id, score=0.0)
        result.failure_reason_code = no_time_reason
        return {"miner_hotkey": "miner-a", "miner_coldkey": "c", "results": [result]}

    harness.job_for = no_time
    assert await harness.tick_and_settle() == 1
    harness.miner_service.spec_publisher.publish_machine_specs.assert_not_awaited()
    pending = harness.lane._pending[new_node]
    assert (pending.failed_runs, pending.attempts) == (0, 1) and pending.not_before > 0
    assert await harness.redis_service.get_validated_executors() == set()


@pytest.mark.asyncio
async def test_a_held_rental_probe_still_delivers_its_pod_states(monkeypatch, wallet):
    """DAH-7816 review: a run held for a rental since the snapshot read the containers of the pods the backend is
    deleting; with no verdict those states were dropped. They go out in the PodStatesReport alone, still no spec."""
    from protocol.vc_protocol.validator_requests import ContainerState, PodContainerState
    from services.task.messages import RentalVerificationMessages

    new_node = str(uuid4())
    harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(new_node)]}, [_Neuron("miner-a")])

    def held(payload, executor_id):
        result = _job_result(executor_id, score=0.0)
        result.failure_reason_code = RentalVerificationMessages.RENTED_SINCE_THE_SNAPSHOT.reason
        result.pod_states = [
            PodContainerState(pod_id="pod-gone", container_state=ContainerState.ABSENT, observed_at=datetime.now(UTC))
        ]
        return {"miner_hotkey": "miner-a", "miner_coldkey": "c", "results": [result]}

    harness.job_for = held
    assert await harness.tick_and_settle() == 1
    harness.miner_service.spec_publisher.publish_machine_specs.assert_not_awaited()
    publish = harness.miner_service.spec_publisher.redis_service.publish
    assert [call.args[0] for call in publish.await_args_list] == ["POD_STATES_CHANNEL"]
    assert [s["pod_id"] for s in publish.await_args.args[1]["pod_states"]] == ["pod-gone"]
    assert harness.lane._pending[new_node].failed_runs == 0


@pytest.mark.asyncio
async def test_a_session_lost_after_snapshot_misses_used_max_attempts_keeps_the_node_queued(
    monkeypatch, wallet
):
    """Snapshot misses (which the fast path allows past MAX_ATTEMPTS) do not make a later lost session
    leave the node to the cycle: that run is bounded only by SESSION_LOST_MAX_RUNS."""
    new_node = str(uuid4())
    harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(new_node)]}, [_Neuron("miner-a")])

    def lost(payload, executor_id):
        result = _job_result(executor_id, score=0.0)
        result.session_lost_in_port_check = True
        return {"miner_hotkey": "miner-a", "miner_coldkey": "c", "results": [result]}

    harness.job_for = lost
    assert await harness.tick_and_settle() == 1
    pending = harness.lane._pending[new_node]
    pending.attempts, pending.not_before = MAX_ATTEMPTS, 0.0  # three earlier snapshot misses
    assert await harness.tick_and_settle() == 1
    assert harness.lane._pending[new_node] is pending and new_node not in harness.lane._left_to_cycle
    assert (pending.attempts, pending.lost_sessions) == (MAX_ATTEMPTS, 2)


@pytest.mark.asyncio
async def test_a_node_that_used_up_its_express_runs_is_left_to_the_cycle_unvalidated(monkeypatch, wallet):
    """DAH-5723: recorded as validated, its wave pass skipped publish_new_executors_at_pass and waited
    for the cycle's end (6-7 min)."""
    from core.config import settings

    monkeypatch.setattr(settings, "EXPRESS_LANE_FAILED_FIRST_PASS_RETRY_ENABLED", False)  # one run is the last
    new_node = str(uuid4())
    harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(new_node)]}, [_Neuron("miner-a")])
    harness.job_for = lambda payload, executor_id: {
        "miner_hotkey": "miner-a",
        "miner_coldkey": "c",
        "results": [_job_result(executor_id, score=0.0)],
    }

    assert await harness.tick_and_settle() == 1

    harness.miner_service.spec_publisher.publish_machine_specs.assert_awaited_once()
    assert await harness.redis_service.get_validated_executors() == set()
    assert new_node in harness.lane._left_to_cycle and new_node not in harness.lane._pending
    assert await harness.tick_and_settle() == 0  # the lane does not run it again


# --- Redis seed and portal auth -------------------------------------------------------------


def test_the_portal_auth_blob_is_what_signature_auth_miner_verifies():
    """lium-platform apps/portal/backend/src/auth/signature_auth.py builds
    AuthenticationPayload(timestamp=..., miner_hotkey=...) and verifies json.dumps(model_dump(),
    sort_keys=True); the two repos agree only on these bytes."""
    keypair = bittensor.Keypair.create_from_uri("//LiumTestValidator")
    blob = portal_miner_auth_blob(keypair.ss58_address, 1_757_174_400)

    assert blob == json.dumps({"miner_hotkey": keypair.ss58_address, "timestamp": 1_757_174_400}, sort_keys=True)
    assert keypair.verify(blob, f"0x{keypair.sign(blob).hex()}")




@pytest.mark.asyncio
async def test_wave_publishes_a_new_executor_that_passed_without_waiting_for_the_cycle():
    """A wave result is listed as soon as its miner answers when the node is new and passed;
    a validated, failed or rented one waits for the cycle's publish."""
    service = MinerService.__new__(MinerService)
    service.spec_publisher = MachineSpecPublisher(AsyncMock())
    service.redis_service = _redis_service()
    service.spec_publisher.publish_machine_specs = AsyncMock()
    new, known, failed, rented = (str(uuid4()) for _ in range(4))
    await service.redis_service.mark_executors_validated([known])
    rented_result = _job_result(rented)
    rented_result.is_rented = True
    job = {
        "miner_hotkey": "miner-hotkey",
        "miner_coldkey": "miner-coldkey",
        "results": [_job_result(new), _job_result(known), _job_result(failed, score=0), rented_result],
    }

    await service.publish_new_executors_at_pass(job)

    service.spec_publisher.publish_machine_specs.assert_awaited_once()
    args, kwargs = service.spec_publisher.publish_machine_specs.await_args
    assert [r.executor_info.uuid for r in args[0]] == [new]
    assert args[1:] == ("miner-hotkey", "miner-coldkey")
    assert kwargs == {"is_whole_miner_batch": False}


@pytest.mark.asyncio
async def test_wave_publishes_nothing_at_pass_while_the_validated_set_is_cold():
    """After a fresh box or Redis wipe the validated set is empty and every executor would look
    new; the first cycle publishes them, as the express lane waits for it."""
    service = MinerService.__new__(MinerService)
    service.spec_publisher = MachineSpecPublisher(AsyncMock())
    service.redis_service = _redis_service()
    service.spec_publisher.publish_machine_specs = AsyncMock()
    job = {"miner_hotkey": "miner-hotkey", "miner_coldkey": "miner-coldkey", "results": [_job_result(str(uuid4()))]}

    await service.publish_new_executors_at_pass(job)

    service.spec_publisher.publish_machine_specs.assert_not_awaited()


# --- The first pass's Redis commands do not queue behind the wave's ------------------------


@pytest.mark.asyncio
async def test_a_first_pass_redis_read_is_not_blocked_by_the_wave_holding_the_command_lock():
    service = _redis_service()
    service.lock = _CommandLock()
    # single commands no longer lock (DAH-5723); the two-command methods still do
    async with service.lock:  # the wave's slot is held
        wave_read = asyncio.create_task(service.first_uncached_at("wave", 1.0, 60))

        async def first_pass_read():
            EXPRESS_REDIS_SLOT.set(True)
            return await service.first_uncached_at("new", 2.0, 60)

        assert await asyncio.wait_for(asyncio.create_task(first_pass_read()), timeout=1) == 2.0
        await asyncio.sleep(0)
        assert not wave_read.done()  # the wave's own commands still wait their turn
    assert await wave_read == 1.0


@pytest.mark.asyncio
async def test_the_express_lane_runs_its_first_pass_in_the_express_redis_slot(monkeypatch, wallet):
    new_node = str(uuid4())
    harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(new_node, registered_seconds_ago=40)]}, [_Neuron("miner-a")])
    slot_seen = []
    job_for = harness.job_for

    def record_slot(payload, executor_id):
        slot_seen.append(EXPRESS_REDIS_SLOT.get())
        return job_for(payload, executor_id)

    harness.job_for = record_slot

    assert await harness.tick_and_settle() == 1
    assert slot_seen == [True]
    assert EXPRESS_REDIS_SLOT.get() is False  # set in the lane's own task only


# --- DAH-5716: a provider-requested recheck of one node ------------------------------------


@pytest.mark.asyncio
async def test_a_recheck_request_is_queued_and_a_bad_id_is_ignored():
    from types import SimpleNamespace

    from clients.compute_client import ComputeClient
    from payload_models.payloads import RecheckExecutorRequest

    redis_service = _redis_service()
    client = SimpleNamespace(
        logging_extra={}, container_service=SimpleNamespace(redis_service=redis_service)
    )
    node = str(uuid4())
    for executor_id in (node, "not-a-uuid"):
        req = RecheckExecutorRequest.model_validate_json(
            json.dumps({"message_type": "RecheckExecutorRequest", "executor_id": executor_id})
        )
        await ComputeClient.handle_recheck_executor(client, req)

    assert await redis_service.get_executor_recheck_requests() == {node}
    assert await redis_service.redis.ttl("express_lane:recheck_requests") > 0


@pytest.mark.asyncio
async def test_a_recheck_asked_once_per_window_is_queued_only_the_first_time():
    redis_service = _redis_service()
    node = str(uuid4())

    first = await redis_service.request_executor_recheck_once(node, 1800)
    await redis_service.srem("express_lane:recheck_requests", node)  # the lane picked it
    again = await redis_service.request_executor_recheck_once(node, 1800)

    assert (first, again) == (True, False)
    assert await redis_service.get_executor_recheck_requests() == set()


@pytest.mark.asyncio
async def test_a_recheck_request_landing_while_the_old_one_ends_survives():
    """Review 4512796524: a request made after the finishing run read the generation is not removed by it."""
    redis_service = _redis_service()
    node = str(uuid4())
    await redis_service.request_executor_recheck(node)
    generation = await redis_service.get_executor_recheck_generation(node)

    make_pipeline = redis_service.redis.pipeline

    def pipeline(*args, **kwargs):
        pipe = make_pipeline(*args, **kwargs)
        read = pipe.hget

        async def hget_then_new_request(*a):
            value = await read(*a)
            if value is not None and int(value) == generation:
                await redis_service.request_executor_recheck(node)  # lands between the read and the removal
            return value

        pipe.hget = hget_then_new_request
        return pipe

    redis_service.redis.pipeline = pipeline
    await redis_service.pop_executor_recheck_request(node, generation)
    assert await redis_service.get_executor_recheck_requests() == {node}

    redis_service.redis.pipeline = make_pipeline
    await redis_service.pop_executor_recheck_request(node, generation + 1)
    assert await redis_service.get_executor_recheck_requests() == set()


@pytest.mark.asyncio
async def test_another_nodes_request_does_not_keep_this_ones_queued():
    """Review 4523252183: B's request touches the shared generations hash while A ends; A's own request still goes."""
    redis_service = _redis_service()
    node_a, node_b = str(uuid4()), str(uuid4())
    await redis_service.request_executor_recheck(node_a)
    generation = await redis_service.get_executor_recheck_generation(node_a)

    make_pipeline = redis_service.redis.pipeline
    landed = []

    def pipeline(*args, **kwargs):
        pipe = make_pipeline(*args, **kwargs)
        read = pipe.hget

        async def hget_then_other_request(*a):
            value = await read(*a)
            if not landed:
                landed.append(True)
                await redis_service.request_executor_recheck(node_b)
            return value

        pipe.hget = hget_then_other_request
        return pipe

    redis_service.redis.pipeline = pipeline
    await redis_service.pop_executor_recheck_request(node_a, generation)

    assert await redis_service.get_executor_recheck_requests() == {node_b}


@pytest.mark.asyncio
async def test_a_request_made_during_an_unrequested_first_pass_survives_it(monkeypatch, wallet):
    """Review 4523252174: the ordinary first pass of a new node did not select the request, so it does not end it."""
    new_node = str(uuid4())
    harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(new_node)]}, [_Neuron("miner-a")])
    harness.release.clear()

    assert await harness.lane.tick() == 1
    await harness.redis_service.request_executor_recheck(new_node)
    harness.release.set()
    await asyncio.gather(*harness.lane._tasks)

    assert await harness.redis_service.get_executor_recheck_requests() == {new_node}


@pytest.mark.asyncio
async def test_a_requested_validated_executor_is_rechecked_once_under_the_caps(monkeypatch, wallet):
    nodes = [str(uuid4()) for _ in range(3)]
    old = [_portal_executor(n, registered_seconds_ago=7 * 86400) for n in nodes]
    harness = _Harness(monkeypatch, {"miner-a": old}, [_Neuron("miner-a")])
    monkeypatch.setattr(harness.settings, "EXPRESS_LANE_MAX_IN_FLIGHT", 4)
    monkeypatch.setattr(harness.settings, "EXPRESS_LANE_MAX_IN_FLIGHT_PER_MINER", 2)
    await harness.redis_service.mark_executors_validated(nodes)

    assert await harness.tick_and_settle() == 0  # validated and long-known: not without a request

    for node in nodes:
        await harness.redis_service.request_executor_recheck(node)
    harness.release.clear()
    assert await harness.lane.tick() == 2  # per-miner cap
    picked = {lease.executor_id for lease in harness.miner_service.locks.recheck_leases()}
    (waiting,) = set(nodes) - picked
    assert waiting not in harness.lane._pending  # the wave does not leave a waiting recheck out
    harness.release.set()
    await asyncio.gather(*harness.lane._tasks)
    assert harness.miner_service.spec_publisher.publish_machine_specs.await_count == 2
    assert await harness.redis_service.get_executor_recheck_requests() == {waiting}

    assert await harness.tick_and_settle() == 1
    assert await harness.redis_service.get_executor_recheck_requests() == set()
    assert await harness.tick_and_settle() == 0  # each request runs once


@pytest.mark.asyncio
async def test_a_central_miner_hotkey_runs_past_the_per_miner_cap_under_the_global_cap(monkeypatch, wallet):
    central = [str(uuid4()) for _ in range(6)]
    self_hosted = [str(uuid4()) for _ in range(3)]
    harness = _Harness(
        monkeypatch,
        {
            "miner-central": [_portal_executor(n) for n in central],
            "miner-a": [_portal_executor(n, registered_seconds_ago=60) for n in self_hosted],
        },
        [_Neuron("miner-central"), _Neuron("miner-a")],
    )
    harness.lane.subtensor_client.hotkeys_routed_via_central_miner = frozenset({"miner-central"})
    monkeypatch.setattr(harness.settings, "EXPRESS_LANE_MAX_IN_FLIGHT", 7)
    monkeypatch.setattr(harness.settings, "EXPRESS_LANE_MAX_IN_FLIGHT_PER_MINER", 2)
    harness.release.clear()

    # The self-hosted nodes are older: 2 of them (its cap), then 5 central ones fill the global 7.
    assert await harness.lane.tick() == 7
    running = {lease.executor_id for lease in harness.miner_service.locks.recheck_leases()}
    assert len(running & set(self_hosted)) == 2
    assert len(running & set(central)) == 5
    assert await harness.lane.tick() == 0  # the global cap still holds

    harness.release.set()
    await asyncio.gather(*harness.lane._tasks)
    assert await harness.tick_and_settle() == 2  # the rest: one central, one self-hosted


@pytest.mark.asyncio
async def test_a_node_is_rechecked_once_when_its_maintenance_window_ends(monkeypatch, wallet):
    node, others_node = str(uuid4()), str(uuid4())
    harness = _Harness(
        monkeypatch,
        {
            "miner-a": [
                _portal_executor(node, registered_seconds_ago=7 * 86400),
                _portal_executor(others_node, registered_seconds_ago=7 * 86400, validator="another-validator"),
            ]
        },
        [_Neuron("miner-a")],
    )
    await harness.redis_service.mark_executors_validated([node, others_node])
    ends_at = datetime.now(UTC) + timedelta(minutes=10)
    harness.inputs.maintenance_ends = {node: ends_at, others_node: ends_at}

    assert await harness.tick_and_settle() == 0  # the window is still running

    ends_at = datetime.now(UTC) - timedelta(seconds=1)
    harness.inputs.maintenance_ends = {node: ends_at, others_node: ends_at}
    assert await harness.tick_and_settle() == 1

    (results, _, _), _ = harness.miner_service.spec_publisher.publish_machine_specs.await_args
    assert [r.executor_info.uuid for r in results] == [node]
    # still the cycle's id, so no counter moves; the backend reads the recheck's start against the window's end
    assert results[0].job_batch_id == CYCLE_BATCH_ID
    assert results[0].check_started_at > ends_at
    assert await harness.redis_service.get_executor_recheck_requests() == set()
    assert await harness.tick_and_settle() == 0  # one recheck per window


def _harness_with_a_requested_recheck_of_a_validated_node(monkeypatch, node: str) -> _Harness:
    return _Harness(
        monkeypatch,
        {"miner-a": [_portal_executor(node, registered_seconds_ago=7 * 86400)]},
        [_Neuron("miner-a")],
    )


async def _request_recheck_of_validated_node(harness: _Harness, node: str) -> None:
    await harness.redis_service.mark_executors_validated([node])
    await harness.redis_service.request_executor_recheck(node)


@pytest.mark.asyncio
async def test_a_recheck_of_a_roce_or_efa_host_never_overlaps_the_next_wave(monkeypatch, wallet):
    node = str(uuid4())
    harness = _harness_with_a_requested_recheck_of_a_validated_node(monkeypatch, node)
    await _request_recheck_of_validated_node(harness, node)
    harness.miner_service.roce_or_efa_host_executor_ids.add(node)
    harness.miner_service.recheck_verdicts.open_wave_results(CYCLE_BATCH_ID, None).close()
    period = harness.settings.BLOCKS_FOR_JOB * express_lane.SECONDS_PER_BLOCK

    # Too close to the next cycle: not started, still requested.
    harness.inputs.started_at = time.monotonic() - period + 200
    assert await harness.tick_and_settle() == 0
    assert await harness.redis_service.get_executor_recheck_requests() == {node}

    # Started, but cut off before the next cycle: asked again, nothing published.
    monkeypatch.setattr(express_lane, "RECHECK_MIN_SECONDS", 0)
    harness.inputs.started_at = (
        time.monotonic() - period + express_lane.RECHECK_MARGIN_SECONDS + 0.2
    )
    harness.release.clear()
    assert await harness.tick_and_settle() == 1
    harness.miner_service.spec_publisher.publish_machine_specs.assert_not_awaited()
    assert harness.miner_service.locks.recheck_leases() == []
    assert await harness.redis_service.get_executor_recheck_requests() == {node}


@pytest.mark.asyncio
async def test_a_recheck_of_a_roce_or_efa_host_waits_for_the_open_wave_to_close(monkeypatch, wallet):
    node = str(uuid4())
    harness = _harness_with_a_requested_recheck_of_a_validated_node(monkeypatch, node)
    await _request_recheck_of_validated_node(harness, node)
    harness.miner_service.roce_or_efa_host_executor_ids.add(node)
    wave_results = harness.miner_service.recheck_verdicts.open_wave_results(CYCLE_BATCH_ID, None)

    launched_while_the_wave_is_open = await harness.tick_and_settle()
    wave_results.close()
    launched_after_the_wave_closed = await harness.tick_and_settle()

    assert (launched_while_the_wave_is_open, launched_after_the_wave_closed) == (0, 1)


@pytest.mark.asyncio
async def test_a_recheck_of_a_validated_node_starts_at_any_minute_and_runs_the_full_check(monkeypatch, wallet):
    node = str(uuid4())
    harness = _harness_with_a_requested_recheck_of_a_validated_node(monkeypatch, node)
    await _request_recheck_of_validated_node(harness, node)
    period = harness.settings.BLOCKS_FOR_JOB * express_lane.SECONDS_PER_BLOCK
    harness.inputs.started_at = time.monotonic() - period + 30  # the next cycle is half a minute away

    launched = await harness.tick_and_settle()

    assert launched == 1
    request = harness.miner_service.request_job_to_miner.await_args.kwargs
    assert request["first_pass"] is False
    assert request["job_timeout"] == harness.settings.JOB_TIME_OUT
    harness.miner_service.spec_publisher.publish_machine_specs.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_recheck_verdict_counts_for_the_wave_open_when_the_recheck_ends(monkeypatch, wallet):
    node = str(uuid4())
    next_cycle_batch_id = "2026-09-22 19:16:12"
    harness = _harness_with_a_requested_recheck_of_a_validated_node(monkeypatch, node)
    await _request_recheck_of_validated_node(harness, node)
    harness.release.clear()
    await harness.lane.tick()  # started under the cycle of CYCLE_BATCH_ID
    wave_results = harness.miner_service.recheck_verdicts.open_wave_results(next_cycle_batch_id, None)

    harness.release.set()
    await asyncio.gather(*harness.lane._tasks)

    results_by_hotkey: dict[str, list[JobResult]] = {}
    coldkeys: dict[str, str | None] = {}
    wave_results.close()
    wave_results.merge_into(results_by_hotkey, coldkeys, {"miner-a"})
    [counted_for_the_cycle] = results_by_hotkey["miner-a"]
    assert counted_for_the_cycle.executor_info.uuid == node
    assert counted_for_the_cycle.job_batch_id == next_cycle_batch_id
    assert coldkeys == {"miner-a": "miner-coldkey"}
    # the report sent at once keeps the id of the cycle whose job files the recheck ran on
    [published_at_once] = harness.miner_service.spec_publisher.publish_machine_specs.await_args.args[0]
    assert published_at_once.job_batch_id == CYCLE_BATCH_ID


@pytest.mark.asyncio
async def test_a_recheck_that_passed_between_two_waves_counts_for_the_next_wave(monkeypatch, wallet):
    node = str(uuid4())
    harness = _harness_with_a_requested_recheck_of_a_validated_node(monkeypatch, node)
    await _request_recheck_of_validated_node(harness, node)
    harness.miner_service.recheck_verdicts.open_wave_results(CYCLE_BATCH_ID, None).close()

    await harness.tick_and_settle()
    next_wave_results = harness.miner_service.recheck_verdicts.open_wave_results("2026-09-22 19:16:12", None)

    assert next_wave_results.has_verdict("miner-a", node)


@pytest.mark.asyncio
async def test_a_recheck_asks_the_wave_to_yield_the_node_and_spends_no_run_until_it_is_free(monkeypatch, wallet):
    node = str(uuid4())
    harness = _harness_with_a_requested_recheck_of_a_validated_node(monkeypatch, node)
    await _request_recheck_of_validated_node(harness, node)
    wave_lease = harness.miner_service.locks.take_for_wave(node, "miner-a")

    launched_while_the_wave_checks_the_node = await harness.tick_and_settle()

    assert launched_while_the_wave_checks_the_node == 0
    assert wave_lease.yield_requested.is_set()
    assert harness.lane._recheck_runs[node] == 0
    assert await harness.redis_service.get_executor_recheck_requests() == {node}
    harness.miner_service.locks.release(wave_lease)
    assert await harness.tick_and_settle() == 1


@pytest.mark.asyncio
async def test_the_wave_is_asked_to_yield_only_as_many_nodes_as_the_lane_has_slots_for(monkeypatch, wallet) -> None:
    slots_of_one_miner = express_lane.settings.EXPRESS_LANE_MAX_IN_FLIGHT_PER_MINER
    nodes = [str(uuid4()) for _ in range(slots_of_one_miner + 1)]
    harness = _Harness(
        monkeypatch,
        {
            "miner-a": [
                _portal_executor(node, registered_seconds_ago=(30 - position) * 86400)
                for position, node in enumerate(nodes)
            ]
        },
        [_Neuron("miner-a")],
    )
    wave_leases = []
    for node in nodes:
        await _request_recheck_of_validated_node(harness, node)
        wave_leases.append(harness.miner_service.locks.take_for_wave(node, "miner-a"))

    await harness.tick_and_settle()
    await harness.tick_and_settle()
    asked_before_any_node_was_free = [lease.yield_requested.is_set() for lease in wave_leases]
    harness.miner_service.locks.release(wave_leases[0])
    harness.release.clear()
    launched_once_the_first_node_is_free = await harness.lane.tick()

    assert asked_before_any_node_was_free == [True] * slots_of_one_miner + [False]
    assert launched_once_the_first_node_is_free == 1
    assert not wave_leases[-1].yield_requested.is_set()
    harness.release.set()
    await asyncio.gather(*harness.lane._tasks)


@pytest.mark.asyncio
async def test_a_new_request_is_not_ended_by_the_waves_check_that_ran_before_it(monkeypatch, wallet) -> None:
    node = str(uuid4())
    harness = _harness_with_a_requested_recheck_of_a_validated_node(monkeypatch, node)
    await _request_recheck_of_validated_node(harness, node)
    harness.miner_service.roce_or_efa_host_executor_ids.add(node)
    harness.miner_service.recheck_verdicts.open_wave_results(CYCLE_BATCH_ID, None)
    await harness.tick_and_settle()
    later_wave_results = harness.miner_service.recheck_verdicts.open_wave_results("2026-09-22 19:16:12", None)
    later_wave_results.record_node_checked_by_wave(_job_result(node), "miner-a")
    await harness.redis_service.request_executor_recheck(node)

    await harness.tick_and_settle()

    assert await harness.redis_service.get_executor_recheck_requests() == {node}


@pytest.mark.asyncio
async def test_a_failed_recheck_that_crossed_into_the_next_wave_goes_out_by_that_waves_rule(
    monkeypatch, wallet
) -> None:
    node = str(uuid4())
    harness = _harness_whose_wave_counts_outages(monkeypatch, node, checked_count=100)
    harness.miner_service.outage_tally = _outage_tally_with_reachable_nodes("2026-09-22 19:16:12", 100)
    await _request_recheck_of_validated_node(harness, node)
    harness.miner_service.recheck_verdicts.open_wave_results("2026-09-22 19:16:12", None)
    harness.job_for = _unreachable_job

    await harness.tick_and_settle()

    publish = harness.miner_service.spec_publisher.publish_machine_specs.await_args
    assert publish.kwargs["published_early"] is True
    assert [failed.job_batch_id for failed in publish.args[0]] == ["2026-09-22 19:16:12"]
    assert harness.miner_service.outage_tally.published_early == {NodeOfMiner.of("miner-a", node)}


@pytest.mark.asyncio
async def test_a_failed_recheck_between_two_waves_is_published_by_the_lane_itself(monkeypatch, wallet) -> None:
    node = str(uuid4())
    harness = _harness_whose_wave_counts_outages(monkeypatch, node, checked_count=0)
    await _request_recheck_of_validated_node(harness, node)
    harness.miner_service.recheck_verdicts.open_wave_results(CYCLE_BATCH_ID, None).close()
    harness.job_for = _unreachable_job

    await harness.tick_and_settle()

    publish = harness.miner_service.spec_publisher.publish_machine_specs.await_args
    assert publish.kwargs["is_express_lane_run"] is True
    assert harness.miner_service.outage_tally.published_early == set()


@pytest.mark.asyncio
async def test_a_passed_recheck_with_other_gpus_than_published_waits_for_the_open_waves_duplicate_pass(
    monkeypatch, wallet
) -> None:
    node = str(uuid4())
    harness = _harness_with_a_requested_recheck_of_a_validated_node(monkeypatch, node)
    await _request_recheck_of_validated_node(harness, node)
    harness.miner_service.spec_publisher.published_gpu_uuids[node] = {"gpu-of-the-last-published-spec"}
    wave_results = harness.miner_service.recheck_verdicts.open_wave_results(CYCLE_BATCH_ID, None)

    def passed_with_another_gpu(payload: MinerJobRequestPayload, executor_id: str) -> dict:
        passed = _job_result(executor_id, job_batch_id=payload.job_batch_id)
        passed.spec = {"gpu": {"count": 1, "details": [{"uuid": "GPU-put-in-since"}]}}
        return {"results": [passed]}

    harness.job_for = passed_with_another_gpu

    await harness.tick_and_settle()

    harness.miner_service.spec_publisher.publish_machine_specs.assert_not_awaited()
    assert wave_results.has_verdict("miner-a", node)
    assert wave_results.keeps_node_for_the_wave(node)
    assert await harness.redis_service.get_executor_recheck_requests() == set()


@pytest.mark.asyncio
async def test_a_passed_recheck_takes_the_node_out_of_the_waves_unreachable_share(monkeypatch, wallet) -> None:
    node = str(uuid4())
    harness = _harness_whose_wave_counts_outages(monkeypatch, node, checked_count=100)
    await _request_recheck_of_validated_node(harness, node)
    harness.miner_service.recheck_verdicts.open_wave_results(CYCLE_BATCH_ID, None)
    tally = harness.miner_service.outage_tally
    tally.add(_unreachable_job(_payload().model_copy(update={"job_batch_id": CYCLE_BATCH_ID}), node)["results"], "miner-a")
    unreachable_before_the_recheck = tally.unreachable_count

    def reachable_job(payload: MinerJobRequestPayload, executor_id: str) -> dict:
        reachable = _job_result(executor_id, job_batch_id=payload.job_batch_id)
        reachable.availability_errors = []
        return {"results": [reachable]}

    harness.job_for = reachable_job

    await harness.tick_and_settle()

    assert (unreachable_before_the_recheck, tally.unreachable_count) == (1, 0)


@pytest.mark.asyncio
async def test_a_passed_recheck_with_other_gpus_than_published_leaves_the_waves_unreachable_share(
    monkeypatch, wallet
) -> None:
    node = str(uuid4())
    harness = _harness_whose_wave_counts_outages(monkeypatch, node, checked_count=100)
    await _request_recheck_of_validated_node(harness, node)
    harness.miner_service.spec_publisher.published_gpu_uuids[node] = {"gpu-of-the-last-published-spec"}
    harness.miner_service.recheck_verdicts.open_wave_results(CYCLE_BATCH_ID, None)
    tally = harness.miner_service.outage_tally
    tally.add(_unreachable_job(_payload().model_copy(update={"job_batch_id": CYCLE_BATCH_ID}), node)["results"], "miner-a")

    def reachable_with_another_gpu(payload: MinerJobRequestPayload, executor_id: str) -> dict:
        reachable = _job_result(executor_id, job_batch_id=payload.job_batch_id)
        reachable.availability_errors = []
        reachable.spec = {"gpu": {"count": 1, "details": [{"uuid": "GPU-put-in-since"}]}}
        return {"results": [reachable]}

    harness.job_for = reachable_with_another_gpu

    await harness.tick_and_settle()

    assert tally.unreachable_count == 0


@pytest.mark.asyncio
async def test_the_wave_learns_that_a_new_node_gone_from_the_portal_gets_no_first_pass(monkeypatch, wallet) -> None:
    node = str(uuid4())
    harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(node)]}, [_Neuron("miner-a")])
    harness.release.clear()
    wave_results = harness.miner_service.recheck_verdicts.open_wave_results(CYCLE_BATCH_ID, None)
    wave_lease = harness.miner_service.locks.take_for_wave(node, "miner-a")
    await harness.lane.tick()
    harness.miner_service.locks.release(wave_lease)
    yielded_node = NodeOfMiner.of("miner-a", node)
    wave_results.note_node_yielded_to_recheck(yielded_node)
    left_to_the_wave = asyncio.create_task(
        wave_results.recheck_leaves_yielded_node_to_the_wave(yielded_node, max_seconds=60)
    )
    await asyncio.sleep(0)
    harness.portal_api.get_all_executors.return_value = {"miner-a": []}

    await harness.lane.tick()

    assert await asyncio.wait_for(left_to_the_wave, timeout=1) is True


@pytest.mark.asyncio
async def test_the_wave_stops_waiting_for_a_yielded_node_once_its_recheck_ends(monkeypatch, wallet) -> None:
    node = str(uuid4())
    harness = _harness_with_a_requested_recheck_of_a_validated_node(monkeypatch, node)
    await _request_recheck_of_validated_node(harness, node)
    wave_results = harness.miner_service.recheck_verdicts.open_wave_results(CYCLE_BATCH_ID, None)
    wave_results.note_node_yielded_to_recheck(NodeOfMiner.of("miner-a", node))

    await harness.tick_and_settle()

    await asyncio.wait_for(wave_results.wait_for_rechecks_of_yielded_nodes(max_seconds=60), timeout=1)
    assert wave_results.has_verdict("miner-a", node)


@pytest.mark.asyncio
async def test_a_slot_reserved_for_a_yielded_node_ends_with_the_waves_check_of_it(monkeypatch, wallet) -> None:
    node = str(uuid4())
    harness = _harness_with_a_requested_recheck_of_a_validated_node(monkeypatch, node)
    await _request_recheck_of_validated_node(harness, node)
    wave_lease = harness.miner_service.locks.take_for_wave(node, "miner-a")
    await harness.tick_and_settle()
    harness.miner_service.locks.release(wave_lease)
    harness.miner_service.roce_or_efa_host_executor_ids.add(node)
    harness.miner_service.recheck_verdicts.open_wave_results(CYCLE_BATCH_ID, None)

    launched = await harness.tick_and_settle()

    assert launched == 0
    assert harness.lane._recheck_pending[node].asked_wave_to_yield is False


@pytest.mark.asyncio
async def test_a_new_node_the_wave_is_checking_is_left_to_the_wave(monkeypatch, wallet):
    node = str(uuid4())
    harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(node)]}, [_Neuron("miner-a")])
    wave_lease = harness.miner_service.locks.take_for_wave(node, "miner-a")

    launched = await harness.tick_and_settle()

    assert launched == 0
    assert not wave_lease.yield_requested.is_set()


@pytest.mark.asyncio
async def test_a_new_node_the_wave_checked_is_not_run_again_before_the_cycle_records_it(monkeypatch, wallet):
    node = str(uuid4())
    harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(node)]}, [_Neuron("miner-a")])
    wave_results = harness.miner_service.recheck_verdicts.open_wave_results(CYCLE_BATCH_ID, None)
    wave_results.record_node_checked_by_wave(_job_result(node), "miner-a")
    wave_results.close()

    launched_before_the_cycle_recorded_it = await harness.tick_and_settle()
    harness.miner_service.recheck_verdicts.note_cycle_recorded_checked_nodes_as_validated()
    launched_after = await harness.tick_and_settle()

    assert (launched_before_the_cycle_recorded_it, launched_after) == (0, 1)


def _unreachable_job(payload: MinerJobRequestPayload, executor_id: str) -> dict:
    unreachable = _job_result(executor_id, score=0.0, job_batch_id=payload.job_batch_id)
    unreachable.availability_errors = [{"code": "EXECUTOR_UNREACHABLE"}]
    return {"results": [unreachable]}


def _harness_whose_wave_counts_outages(monkeypatch, node: str, checked_count: int) -> _Harness:
    harness = _harness_with_a_requested_recheck_of_a_validated_node(monkeypatch, node)
    harness.miner_service.task_service = SimpleNamespace(held_resets={})
    harness.miner_service.outage_tally = _outage_tally_with_reachable_nodes(CYCLE_BATCH_ID, checked_count)
    return harness


def _outage_tally_with_reachable_nodes(job_batch_id: str, checked_count: int) -> RunningOutageTally:
    tally = RunningOutageTally(job_batch_id)
    reachable_nodes = [_job_result(str(uuid4()), job_batch_id=job_batch_id) for _ in range(checked_count)]
    for reachable in reachable_nodes:
        reachable.availability_errors = []
    tally.add(reachable_nodes, "miner-b")
    return tally


@pytest.mark.asyncio
async def test_a_failed_recheck_waits_for_the_cycles_report_while_too_few_nodes_were_checked(
    monkeypatch, wallet
) -> None:
    node = str(uuid4())
    harness = _harness_whose_wave_counts_outages(monkeypatch, node, checked_count=0)
    await _request_recheck_of_validated_node(harness, node)
    wave_results = harness.miner_service.recheck_verdicts.open_wave_results(CYCLE_BATCH_ID, None)
    harness.job_for = _unreachable_job

    await harness.tick_and_settle()

    harness.miner_service.spec_publisher.publish_machine_specs.assert_not_awaited()
    assert harness.miner_service.outage_tally.published_early == set()
    assert wave_results.has_verdict("miner-a", node)
    assert await harness.redis_service.get_executor_recheck_requests() == set()


@pytest.mark.asyncio
async def test_a_failed_recheck_goes_out_as_an_early_availability_failure_of_the_wave(monkeypatch, wallet) -> None:
    node = str(uuid4())
    harness = _harness_whose_wave_counts_outages(monkeypatch, node, checked_count=100)
    await _request_recheck_of_validated_node(harness, node)
    harness.miner_service.recheck_verdicts.open_wave_results(CYCLE_BATCH_ID, None)
    harness.job_for = _unreachable_job

    await harness.tick_and_settle()

    publish = harness.miner_service.spec_publisher.publish_machine_specs.await_args
    assert publish.kwargs["published_early"] is True
    assert harness.miner_service.outage_tally.published_early == {NodeOfMiner.of("miner-a", node)}


@pytest.mark.asyncio
async def test_a_passed_recheck_ends_the_nodes_earlier_early_availability_failure(monkeypatch, wallet) -> None:
    node = str(uuid4())
    harness = _harness_whose_wave_counts_outages(monkeypatch, node, checked_count=100)
    await _request_recheck_of_validated_node(harness, node)
    harness.miner_service.outage_tally.published_early.add(NodeOfMiner.of("miner-a", node))

    await harness.tick_and_settle()

    assert harness.miner_service.outage_tally.published_early == set()


@pytest.mark.asyncio
async def test_a_passed_recheck_the_backend_did_not_receive_keeps_the_nodes_early_availability_failure(
    monkeypatch, wallet
) -> None:
    node = str(uuid4())
    harness = _harness_whose_wave_counts_outages(monkeypatch, node, checked_count=100)
    await _request_recheck_of_validated_node(harness, node)
    published_early_node = NodeOfMiner.of("miner-a", node)
    harness.miner_service.outage_tally.published_early.add(published_early_node)
    harness.miner_service.spec_publisher.redis_service.publish = AsyncMock(return_value=0)

    await harness.tick_and_settle()

    assert harness.miner_service.outage_tally.published_early == {published_early_node}


@pytest.mark.asyncio
async def test_the_wave_is_not_asked_to_yield_a_node_it_also_checks_for_another_miner(monkeypatch, wallet) -> None:
    node = str(uuid4())
    harness = _harness_with_a_requested_recheck_of_a_validated_node(monkeypatch, node)
    await _request_recheck_of_validated_node(harness, node)
    own_miners_wave_lease = harness.miner_service.locks.take_for_wave(node, "miner-a")
    harness.miner_service.locks.take_for_wave(node, "miner-b")

    await harness.tick_and_settle()

    assert not own_miners_wave_lease.yield_requested.is_set()


@pytest.mark.asyncio
async def test_the_wave_keeps_waiting_for_a_recheck_the_validator_lost_and_repeats_at_once(monkeypatch, wallet) -> None:
    node = str(uuid4())
    harness = _harness_with_a_requested_recheck_of_a_validated_node(monkeypatch, node)
    await _request_recheck_of_validated_node(harness, node)
    wave_results = harness.miner_service.recheck_verdicts.open_wave_results(CYCLE_BATCH_ID, None)
    wave_results.note_node_yielded_to_recheck(NodeOfMiner.of("miner-a", node))

    def lost_session_job(payload: MinerJobRequestPayload, executor_id: str) -> dict:
        lost = _job_result(executor_id, score=0.0, job_batch_id=payload.job_batch_id)
        lost.session_lost_in_port_check = True
        return {"results": [lost]}

    harness.job_for = lost_session_job
    await harness.tick_and_settle()
    wait = asyncio.create_task(wave_results.wait_for_rechecks_of_yielded_nodes(max_seconds=60))
    await asyncio.sleep(0)
    waits_after_the_lost_run = not wait.done()
    harness.job_for = lambda payload, executor_id: {"results": [_job_result(executor_id, job_batch_id=payload.job_batch_id)]}

    await harness.tick_and_settle()
    await asyncio.wait_for(wait, timeout=1)

    assert waits_after_the_lost_run
    assert wave_results.has_verdict("miner-a", node)


@pytest.mark.asyncio
async def test_the_wave_stops_waiting_for_a_yielded_node_whose_recheck_request_is_gone(monkeypatch, wallet) -> None:
    node = str(uuid4())
    harness = _harness_with_a_requested_recheck_of_a_validated_node(monkeypatch, node)
    await _request_recheck_of_validated_node(harness, node)
    wave_results = harness.miner_service.recheck_verdicts.open_wave_results(CYCLE_BATCH_ID, None)
    wave_lease = harness.miner_service.locks.take_for_wave(node, "miner-a")
    await harness.tick_and_settle()
    wave_results.note_node_yielded_to_recheck(NodeOfMiner.of("miner-a", node))
    harness.miner_service.locks.release(wave_lease)
    await harness.redis_service.pop_executor_recheck_request(
        node, await harness.redis_service.get_executor_recheck_generation(node)
    )

    launched = await harness.tick_and_settle()

    assert launched == 0
    await asyncio.wait_for(wave_results.wait_for_rechecks_of_yielded_nodes(max_seconds=60), timeout=1)


@pytest.mark.asyncio
async def test_the_waves_check_of_a_yielded_node_learns_that_the_lane_will_not_recheck_it(monkeypatch, wallet) -> None:
    node = str(uuid4())
    harness = _harness_with_a_requested_recheck_of_a_validated_node(monkeypatch, node)
    await _request_recheck_of_validated_node(harness, node)
    wave_results = harness.miner_service.recheck_verdicts.open_wave_results(CYCLE_BATCH_ID, None)
    wave_lease = harness.miner_service.locks.take_for_wave(node, "miner-a")
    await harness.tick_and_settle()
    harness.miner_service.locks.release(wave_lease)
    wave_results.note_node_yielded_to_recheck(NodeOfMiner.of("miner-a", node))
    left_to_the_wave = asyncio.create_task(
        wave_results.recheck_leaves_yielded_node_to_the_wave(NodeOfMiner.of("miner-a", node), max_seconds=60)
    )
    await asyncio.sleep(0)
    harness.lane.backend_client.get_all_rented_executors.return_value = RentedExecutorsResponse(
        executors={
            node: RentedExecutor(
                miner_hotkey="miner-a", executor_ip_address="192.0.2.20", executor_ip_port="8080", pods=[]
            )
        }
    )

    await harness.tick_and_settle()

    assert await asyncio.wait_for(left_to_the_wave, timeout=1) is True


@pytest.mark.asyncio
async def test_a_recheck_cancelled_while_its_request_is_closed_still_frees_the_node(monkeypatch, wallet) -> None:
    node = str(uuid4())
    harness = _harness_with_a_requested_recheck_of_a_validated_node(monkeypatch, node)
    await _request_recheck_of_validated_node(harness, node)
    monkeypatch.setattr(express_lane, "RECHECK_MAX_RUNS", 1)
    harness.job_for = lambda payload, executor_id: {"results": [_job_result(executor_id, score=0.0)]}
    close_request = AsyncMock(side_effect=asyncio.CancelledError())
    monkeypatch.setattr(harness.lane, "_end_recheck", close_request)

    await harness.tick_and_settle()

    assert close_request.await_count > 0
    assert harness.miner_service.locks.owner_of(node) is None
    assert not harness.lane._directories_in_use


@pytest.mark.asyncio
async def test_the_wave_stops_waiting_for_a_yielded_node_that_was_rented_before_its_recheck_began(
    monkeypatch, wallet
) -> None:
    node = str(uuid4())
    harness = _harness_with_a_requested_recheck_of_a_validated_node(monkeypatch, node)
    await _request_recheck_of_validated_node(harness, node)
    wave_results = harness.miner_service.recheck_verdicts.open_wave_results(CYCLE_BATCH_ID, None)
    wave_lease = harness.miner_service.locks.take_for_wave(node, "miner-a")
    await harness.tick_and_settle()
    wave_results.note_node_yielded_to_recheck(NodeOfMiner.of("miner-a", node))
    harness.miner_service.locks.release(wave_lease)
    harness.lane.backend_client.get_all_rented_executors.return_value = RentedExecutorsResponse(
        executors={
            node: RentedExecutor(
                miner_hotkey="miner-a", executor_ip_address="192.0.2.20", executor_ip_port="8080", pods=[]
            )
        }
    )

    launched = await harness.tick_and_settle()

    assert launched == 0
    await asyncio.wait_for(wave_results.wait_for_rechecks_of_yielded_nodes(max_seconds=60), timeout=1)


@pytest.mark.asyncio
async def test_rechecks_the_wave_must_run_itself_take_no_slot_from_the_miners_other_nodes(
    monkeypatch, wallet
) -> None:
    rented_nodes = [str(uuid4()) for _ in range(express_lane.settings.EXPRESS_LANE_MAX_IN_FLIGHT_PER_MINER)]
    idle_node = str(uuid4())
    harness = _Harness(
        monkeypatch,
        {
            "miner-a": [
                *(_portal_executor(rented, registered_seconds_ago=30 * 86400) for rented in rented_nodes),
                _portal_executor(idle_node, registered_seconds_ago=7 * 86400),
            ]
        },
        [_Neuron("miner-a")],
    )
    for node in (*rented_nodes, idle_node):
        await _request_recheck_of_validated_node(harness, node)
    harness.lane.backend_client.get_all_rented_executors.return_value = RentedExecutorsResponse(
        executors={
            rented: RentedExecutor(
                miner_hotkey="miner-a", executor_ip_address="192.0.2.20", executor_ip_port="8080", pods=[]
            )
            for rented in rented_nodes
        }
    )
    harness.miner_service.recheck_verdicts.open_wave_results(CYCLE_BATCH_ID, None)

    launched = await harness.tick_and_settle()

    assert launched == 1
    assert harness.miner_service.request_job_to_miner.await_args.kwargs["executor_id"] == idle_node


@pytest.mark.asyncio
async def test_a_recheck_the_wave_must_run_itself_ends_once_a_later_wave_checked_the_node(
    monkeypatch, wallet
) -> None:
    node = str(uuid4())
    harness = _harness_with_a_requested_recheck_of_a_validated_node(monkeypatch, node)
    await _request_recheck_of_validated_node(harness, node)
    harness.miner_service.roce_or_efa_host_executor_ids.add(node)
    harness.miner_service.recheck_verdicts.open_wave_results(CYCLE_BATCH_ID, None)
    await harness.tick_and_settle()
    later_wave_results = harness.miner_service.recheck_verdicts.open_wave_results("2026-09-22 19:16:12", None)
    later_wave_results.record_node_checked_by_wave(_job_result(node), "miner-a")

    launched = await harness.tick_and_settle()

    assert launched == 0
    assert await harness.redis_service.get_executor_recheck_requests() == set()


@pytest.mark.asyncio
async def test_a_recheck_that_lost_its_session_never_replaces_the_waves_own_check(monkeypatch, wallet) -> None:
    node = str(uuid4())
    harness = _harness_with_a_requested_recheck_of_a_validated_node(monkeypatch, node)
    await _request_recheck_of_validated_node(harness, node)
    wave_results = harness.miner_service.recheck_verdicts.open_wave_results(CYCLE_BATCH_ID, None)
    wave_pass = _job_result(node, job_batch_id=CYCLE_BATCH_ID)

    def lost_session_job(payload: MinerJobRequestPayload, executor_id: str) -> dict:
        lost = _job_result(executor_id, score=0.0, job_batch_id=payload.job_batch_id)
        lost.session_lost_in_port_check = True
        return {"results": [lost]}

    harness.job_for = lost_session_job

    await harness.tick_and_settle()

    assert wave_results.rows_counted_for_the_cycle("miner-a", [wave_pass]) == [wave_pass]


@pytest.mark.asyncio
async def test_a_recheck_that_withheld_its_verdict_never_replaces_the_waves_own_check(monkeypatch, wallet) -> None:
    node = str(uuid4())
    harness = _harness_with_a_requested_recheck_of_a_validated_node(monkeypatch, node)
    await _request_recheck_of_validated_node(harness, node)
    wave_results = harness.miner_service.recheck_verdicts.open_wave_results(CYCLE_BATCH_ID, None)
    wave_pass = _job_result(node, job_batch_id=CYCLE_BATCH_ID)

    def withheld_verdict_job(payload: MinerJobRequestPayload, executor_id: str) -> dict:
        withheld = _job_result(executor_id, score=0.0, job_batch_id=payload.job_batch_id)
        withheld.failure_reason_code = PortCountMessages.VERDICT_WITHHELD_PORT_CHECK_DEFERRED.reason
        return {"results": [withheld]}

    harness.job_for = withheld_verdict_job

    await harness.tick_and_settle()

    assert wave_results.rows_counted_for_the_cycle("miner-a", [wave_pass]) == [wave_pass]
    harness.miner_service.spec_publisher.publish_machine_specs.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_recheck_the_validator_lost_its_session_in_runs_again_at_the_next_tick(monkeypatch, wallet):
    node = str(uuid4())
    harness = _harness_with_a_requested_recheck_of_a_validated_node(monkeypatch, node)
    await _request_recheck_of_validated_node(harness, node)

    def lost(payload, executor_id):
        result = _job_result(executor_id, score=0.0)
        result.session_lost_in_port_check = True
        return {"results": [result]}

    harness.job_for = lost

    await harness.tick_and_settle()

    assert harness.lane._recheck_pending[node].not_before <= time.monotonic()
    assert harness.lane._recheck_runs[node] == 0


@pytest.mark.asyncio
async def test_a_recheck_survives_a_deferral_and_ends_with_its_run_budget(monkeypatch, wallet):
    import core.express_lane as express_lane

    node = str(uuid4())
    harness = _Harness(
        monkeypatch,
        {"miner-a": [_portal_executor(node, registered_seconds_ago=7 * 86400)]},
        [_Neuron("miner-a")],
    )
    harness.job_for = lambda payload, executor_id: {"results": []}  # the miner did not return it
    await harness.redis_service.mark_executors_validated([node])
    await harness.redis_service.request_executor_recheck(node)

    assert await harness.tick_and_settle() == 1
    assert await harness.redis_service.get_executor_recheck_requests() == {node}
    assert node not in harness.lane._pending  # never queued: the wave keeps scoring it

    for _ in range(express_lane.RECHECK_MAX_RUNS - 1):
        harness.lane._recheck_pending[node].not_before = 0.0  # the deferral holds it until then
        assert await harness.tick_and_settle() == 1
    assert await harness.redis_service.get_executor_recheck_requests() == set()
    assert await harness.tick_and_settle() == 0
    harness.miner_service.spec_publisher.publish_machine_specs.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_request_made_during_the_budgets_last_run_stays_queued(monkeypatch, wallet):
    """Review 4510532999: the last run ended the request after it finished, so a provider's new request made while
    it ran was deleted with it when the run came back with no executor."""
    import core.express_lane as express_lane

    node = str(uuid4())
    harness = _Harness(
        monkeypatch,
        {"miner-a": [_portal_executor(node, registered_seconds_ago=7 * 86400)]},
        [_Neuron("miner-a")],
    )
    harness.job_for = lambda payload, executor_id: {"results": []}  # the miner did not return it
    await harness.redis_service.mark_executors_validated([node])
    await harness.redis_service.request_executor_recheck(node)
    for _ in range(express_lane.RECHECK_MAX_RUNS - 1):
        assert await harness.tick_and_settle() == 1
        harness.lane._recheck_pending[node].not_before = 0.0

    harness.release.clear()
    assert await harness.lane.tick() == 1  # the budget's last run, held open
    await harness.redis_service.request_executor_recheck(node)
    harness.release.set()
    await asyncio.gather(*harness.lane._tasks)

    assert await harness.redis_service.get_executor_recheck_requests() == {node}
    assert await harness.tick_and_settle() == 1  # the new request gets its own runs


@pytest.mark.asyncio
async def test_a_recheck_that_never_starts_keeps_its_request_and_budget(monkeypatch, wallet):
    node = str(uuid4())
    harness = _Harness(
        monkeypatch,
        {"miner-a": [_portal_executor(node, registered_seconds_ago=7 * 86400)]},
        [_Neuron("miner-a")],
    )
    await harness.redis_service.mark_executors_validated([node])
    await harness.redis_service.request_executor_recheck(node)
    rented = harness.lane.backend_client.get_all_rented_executors
    rented.return_value = None  # the launch gives up before any run

    for _ in range(3):
        assert await harness.tick_and_settle() == 0
    assert await harness.redis_service.get_executor_recheck_requests() == {node}
    assert harness.lane._recheck_runs[node] == 0

    rented.return_value = RentedExecutorsResponse(executors={})
    assert await harness.tick_and_settle() == 1
    assert await harness.redis_service.get_executor_recheck_requests() == set()


@pytest.mark.asyncio
async def test_a_failed_recheck_runs_again_when_the_first_pass_retry_is_on(monkeypatch, wallet):
    node = str(uuid4())
    harness = _Harness(
        monkeypatch,
        {"miner-a": [_portal_executor(node, registered_seconds_ago=7 * 86400)]},
        [_Neuron("miner-a")],
    )
    monkeypatch.setattr(harness.settings, "EXPRESS_LANE_FAILED_FIRST_PASS_RETRY_ENABLED", True)
    harness.job_for = lambda payload, executor_id: {
        "results": [_job_result(executor_id, score=0.0, job_batch_id=payload.job_batch_id)]
    }
    await harness.redis_service.mark_executors_validated([node])
    await harness.redis_service.request_executor_recheck(node)

    assert await harness.tick_and_settle() == 1
    assert await harness.redis_service.get_executor_recheck_requests() == {node}
    harness.lane._recheck_pending[node].not_before = 0.0  # FIRST_PASS_FAILED_RETRY_SECONDS later
    assert await harness.tick_and_settle() == 1  # the retry, the budget's last run
    assert harness.miner_service.spec_publisher.publish_machine_specs.await_count == 2
    assert await harness.redis_service.get_executor_recheck_requests() == set()
    assert await harness.tick_and_settle() == 0


@pytest.mark.asyncio
async def test_a_recheck_whose_sessions_are_lost_keeps_its_runs_for_a_verdict(monkeypatch, wallet):
    """Review 4491025356: a lost session in the port check is no verdict, so it spends none of the
    recheck's runs; the request still ends after SESSION_LOST_MAX_RUNS lost sessions."""
    import core.express_lane as express_lane

    node = str(uuid4())
    harness = _Harness(
        monkeypatch,
        {"miner-a": [_portal_executor(node, registered_seconds_ago=7 * 86400)]},
        [_Neuron("miner-a")],
    )

    def lost(payload, executor_id):
        result = _job_result(executor_id, score=0.0)
        result.session_lost_in_port_check = True
        return {"miner_hotkey": "miner-a", "miner_coldkey": "c", "results": [result]}

    harness.job_for = lost
    await harness.redis_service.mark_executors_validated([node])
    await harness.redis_service.request_executor_recheck(node)

    for _ in range(express_lane.RECHECK_MAX_RUNS):
        assert await harness.tick_and_settle() == 1
        pending = harness.lane._recheck_pending[node]
        assert pending.not_before > 0  # the deferral outlives the tick
        pending.not_before = 0.0
    assert await harness.redis_service.get_executor_recheck_requests() == {node}

    harness.job_for = lambda payload, executor_id: {
        "results": [_job_result(executor_id, job_batch_id=payload.job_batch_id)]
    }
    assert await harness.tick_and_settle() == 1
    harness.miner_service.spec_publisher.publish_machine_specs.assert_awaited_once()
    assert await harness.redis_service.get_executor_recheck_requests() == set()

    harness.job_for = lost
    await harness.redis_service.request_executor_recheck(node)
    for _ in range(SESSION_LOST_MAX_RUNS):
        assert await harness.tick_and_settle() == 1
        if node in harness.lane._recheck_pending:
            harness.lane._recheck_pending[node].not_before = 0.0
    assert await harness.redis_service.get_executor_recheck_requests() == set()
    assert await harness.tick_and_settle() == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("covers", [True, False])
async def test_a_first_pass_the_rollout_explains_is_left_to_the_cycle_not_published_as_a_zero(
    monkeypatch, wallet, covers
):
    """lio#2389 review: an OUTDATED zero published here would take a node updating right after a mid-cycle push off
    the rent list; the cycle withholds that verdict in the rollout window, so the lane leaves the node to it."""
    from services.executor_rollout import RolloutWindow
    from services.task.messages import ExecutorImageMessages

    new_node = str(uuid4())
    harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(new_node)]}, [_Neuron("miner-a")])
    harness.inputs.job_block = 100
    window = RolloutWindow(
        digest="sha256:" + "b" * 64,
        previous_digest="sha256:" + "a" * 64,
        started_at=datetime.now(UTC),
        opened_job_block=100,
        cycles_seen=1 if covers else 0,
        grace_cycles=2,
    )
    harness.inputs.rollout_window = window

    def outdated(payload, executor_id):
        result = _job_result(executor_id, score=0.0)
        result.failure_reason_code = ExecutorImageMessages.OUTDATED.reason
        return {"miner_hotkey": "miner-a", "miner_coldkey": "c", "results": [result]}

    harness.job_for = outdated
    assert await harness.tick_and_settle() == 1

    if covers:
        harness.miner_service.spec_publisher.publish_machine_specs.assert_not_awaited()
        assert new_node in harness.lane._left_to_cycle and new_node not in harness.lane._pending
    else:
        harness.miner_service.spec_publisher.publish_machine_specs.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_run_the_validators_redis_ended_is_left_to_the_cycle_not_published_as_a_zero(monkeypatch, wallet):
    """DAH-5805: the cycle withholds a run its own Redis ended; the lane publishes no zero for it either."""
    from services.task.models import VALIDATOR_REDIS_UNAVAILABLE

    node = str(uuid4())
    harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(node)]}, [_Neuron("miner-a")])

    def redis_ended(payload, executor_id):
        result = _job_result(executor_id, score=0.0)
        result.failure_reason_code = VALIDATOR_REDIS_UNAVAILABLE
        return {"miner_hotkey": "miner-a", "miner_coldkey": "c", "results": [result]}

    harness.job_for = redis_ended
    assert await harness.tick_and_settle() == 1

    harness.miner_service.spec_publisher.publish_machine_specs.assert_not_awaited()
    assert node in harness.lane._left_to_cycle and node not in harness.lane._pending


@pytest.mark.asyncio
@pytest.mark.parametrize("pushed_mid_cycle", [True, False])
async def test_an_outdated_failure_after_a_push_that_landed_mid_cycle_is_left_to_the_cycle(
    monkeypatch, wallet, pushed_mid_cycle
):
    """lio#2389 review 4697119137: the window the cycle read at its start does not cover a push that lands after it;
    the cycle end's read opens a window on this cycle and withholds the OUTDATED zero, so the lane must not publish
    it. Only the registry read tells that push apart, and it never counts a cycle."""
    from services.executor_rollout import RolloutWindow
    from services.task.messages import ExecutorImageMessages

    node = str(uuid4())
    harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(node)]}, [_Neuron("miner-a")])
    harness.inputs.job_block = 100
    old = "sha256:" + "a" * 64
    harness.inputs.rollout_window = RolloutWindow(
        digest=old, previous_digest=None, started_at=None, opened_job_block=None, cycles_seen=0, grace_cycles=2
    )
    harness.lane.registry_digest = AsyncMock(return_value="sha256:" + "b" * 64 if pushed_mid_cycle else old)

    def outdated(payload, executor_id):
        result = _job_result(executor_id, score=0.0)
        result.failure_reason_code = ExecutorImageMessages.OUTDATED.reason
        return {"miner_hotkey": "miner-a", "miner_coldkey": "c", "results": [result]}

    harness.job_for = outdated
    assert await harness.tick_and_settle() == 1

    harness.lane.registry_digest.assert_awaited_once()
    if pushed_mid_cycle:
        harness.miner_service.spec_publisher.publish_machine_specs.assert_not_awaited()
        assert node in harness.lane._left_to_cycle
    else:
        harness.miner_service.spec_publisher.publish_machine_specs.assert_awaited_once()

@pytest.mark.asyncio
async def test_a_passed_result_is_published_without_reading_the_rollout_window(monkeypatch, wallet):
    """lio#2389 review 4694852173: only a failure can be withheld, so a pass never looks at the rollout window."""
    import core.express_lane as express_lane
    from services.executor_rollout import RolloutWindow

    grace = Mock(return_value=None)
    monkeypatch.setattr(express_lane, "rollout_grace_reason", grace)
    node = str(uuid4())
    harness = _Harness(monkeypatch, {"miner-a": [_portal_executor(node)]}, [_Neuron("miner-a")])
    harness.lane.registry_digest = AsyncMock(return_value="sha256:" + "c" * 64)
    harness.inputs.job_block = 100
    harness.inputs.rollout_window = RolloutWindow(
        digest="sha256:" + "b" * 64,
        previous_digest="sha256:" + "a" * 64,
        started_at=datetime.now(UTC),
        opened_job_block=100,
        cycles_seen=1,
        grace_cycles=2,
    )

    assert await harness.tick_and_settle() == 1

    grace.assert_not_called()
    harness.lane.registry_digest.assert_not_awaited()
    harness.miner_service.spec_publisher.publish_machine_specs.assert_awaited_once()
