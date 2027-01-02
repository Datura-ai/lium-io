"""DAH-5635: an unrented node that failed with an availability error is published as soon as its
miner answers, while the cycle's share so far does not look like our own outage."""

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from datura.requests.miner_requests import ExecutorSSHInfo
from core.miner_wave import MinerWave
from core.wave_rollout import WaveRollout
from services.machine_spec_publisher import MachineSpecPublisher
from services.miner_service import MinerService
from services.node_check_locks import NodeOfMiner
from services.task.availability import (
    RunningOutageTally,
    silence_availability_errors_on_our_own_outage,
)
from services.task.models import JobResult, ValidationEvent
from services.wave_node_results import WaveNodeResults

BATCH = "2026-11-03 13:20:00"
SSH = {"reason_code": "EXECUTOR_SSH_UNREACHABLE", "reach_source": "validator"}
BY_MINER = {"reason_code": "EXECUTOR_UNREACHABLE_BY_MINER", "reach_source": "miner"}
GPU_LOST = {"reason_code": "GPU_LOST", "reach_source": "validator"}


def _result(errors, *, rented=False, passed=False, batch=BATCH) -> JobResult:
    return JobResult(
        spec={"gpu": {"count": 1}},
        executor_info=ExecutorSSHInfo(
            uuid=str(uuid4()), address="10.0.0.5", port=8080, ssh_username="root", ssh_port=2200,
            python_path="/usr/bin/python3", root_dir="/root/app",
        ),
        score=1.0 if passed else 0,
        job_score=1.0 if passed else 0,
        job_batch_id=batch,
        log_status="info" if passed else "error",
        log_text="x",
        gpu_model="NVIDIA H100 80GB HBM3" if passed else None,
        gpu_count=1 if passed else 0,
        is_rented=rented,
        availability_errors=errors,
    )


def _service(tally: RunningOutageTally | None, held_resets: dict | None = None) -> MinerService:
    service = MinerService.__new__(MinerService)
    service.spec_publisher = MachineSpecPublisher(AsyncMock())
    service.outage_tally = tally
    service.spec_publisher.publish_machine_specs = AsyncMock()
    service.task_service = SimpleNamespace(held_resets=held_resets or {})
    return service


def _job(results) -> dict:
    return {"miner_hotkey": "miner-hotkey", "miner_coldkey": "miner-coldkey", "results": results}


def _healthy(count: int) -> list[JobResult]:
    return [_result([], passed=True) for _ in range(count)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("candidate", "on_the_rented_list", "published"),
    [
        (_result([SSH]), False, True),
        (_result([GPU_LOST]), False, True),
        # the failure is built before the result knows its rentals (is_rented False): the cycle's rented list decides
        (_result([SSH]), True, False),
        (_result([], passed=True), False, False),
        (_result([BY_MINER]), False, False),
        (_result(None), False, False),
        (_result([SSH], batch="2026-11-03 13:00:00"), False, False),
    ],
    ids=["ssh-unreachable", "gpu-lost", "rented", "success", "miner-only", "never-checked", "other-batch"],
)
async def test_only_an_unrented_validator_reading_that_failed_is_published_early(
    candidate, on_the_rented_list, published
):
    rented = frozenset({str(candidate.executor_info.uuid).upper()}) if on_the_rented_list else frozenset()
    service = _service(RunningOutageTally(BATCH, frozenset(uuid.lower() for uuid in rented)))

    await service.publish_unreachable_early(_job(_healthy(9) + [candidate]))

    if published:
        service.spec_publisher.publish_machine_specs.assert_awaited_once()
        args, kwargs = service.spec_publisher.publish_machine_specs.await_args
        assert args == ([candidate], "miner-hotkey", "miner-coldkey")
        assert kwargs == {"is_whole_miner_batch": False, "published_early": True}
        assert candidate.scored_at is None
        assert service.outage_tally.published_early == {NodeOfMiner.of("miner-hotkey", candidate.executor_info.uuid)}
    else:
        service.spec_publisher.publish_machine_specs.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("jobs", "published_by_job"),
    [
        # four checked results: the share carries no signal yet; the fifth makes it trusted
        ([[_result([SSH])] + _healthy(3), _healthy(1) + [_result([SSH])]], [0, 1]),
        # most of the cycle so far failed at the connect: our own outage, nothing goes early
        ([_healthy(2), [_result([SSH]) for _ in range(4)]], [0, 0]),
        # the share turns into an outage after an early publish: later failures wait for the cycle
        ([_healthy(8) + [_result([SSH])], [_result([SSH]) for _ in range(10)]], [1, 0]),
    ],
    ids=["below-smallest-fleet", "own-outage", "turns-into-outage"],
)
async def test_nothing_is_published_early_while_the_running_share_is_untrusted(jobs, published_by_job):
    service = _service(RunningOutageTally(BATCH))

    for results, expected in zip(jobs, published_by_job):
        service.spec_publisher.publish_machine_specs.reset_mock()
        await service.publish_unreachable_early(_job(results))
        published = service.spec_publisher.publish_machine_specs.await_args[0][0] if service.spec_publisher.publish_machine_specs.await_args else []
        assert len(published) == expected


@pytest.mark.asyncio
async def test_no_tally_publishes_nothing_and_a_failing_publish_never_fails_the_wave():
    no_tally = _service(None)
    await no_tally.publish_unreachable_early(_job(_healthy(9) + [_result([SSH])]))
    no_tally.spec_publisher.publish_machine_specs.assert_not_awaited()

    failing = _service(RunningOutageTally(BATCH))
    failing.spec_publisher.publish_machine_specs = AsyncMock(side_effect=RuntimeError("redis down"))
    await failing.publish_unreachable_early(_job(_healthy(9) + [_result([SSH])]))


def test_the_cycle_end_silencer_gives_nodes_published_early_their_state_from_before_the_cycle():
    """Nodes published early, then the cycle turns out to be our outage: each gets back what the last cycle
    published for it (a GPU-fault entry found now stays on top). One this process never published keeps None,
    as does every node not published early: the backend leaves their stored errors alone."""
    tally = RunningOutageTally(BATCH)
    listed, hidden, gpu, unknown = _result([SSH]), _result([SSH]), _result([SSH, GPU_LOST]), _result([SSH])
    tally.published_early = {NodeOfMiner.of("miner-hotkey", r.executor_info.uuid) for r in (listed, hidden, gpu, unknown)}
    before = {
        str(listed.executor_info.uuid).lower(): [],
        str(hidden.executor_info.uuid).lower(): [BY_MINER],
        str(gpu.executor_info.uuid).lower(): [],
    }
    later = [_result([SSH]) for _ in range(6)]
    cycle = [listed, hidden, gpu, unknown, *later]

    assert silence_availability_errors_on_our_own_outage(cycle) == 10
    tally.restore_published_early(cycle, before, "miner-hotkey")

    assert listed.availability_errors == []
    assert hidden.availability_errors == [BY_MINER]
    assert gpu.availability_errors == [GPU_LOST]
    assert unknown.availability_errors is None
    assert all(result.availability_errors is None for result in later)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("whole_batch", "express", "publish_fails", "recorded"),
    [(True, False, False, True), (False, False, False, False), (False, True, False, True), (True, False, True, False)],
)
async def test_only_the_cycle_publish_records_what_it_sent(monkeypatch, whole_batch, express, publish_fails, recorded):
    # review 4510532986: an express publish records its list too, and a failed publish records nothing
    service = MachineSpecPublisher(AsyncMock())
    service.cycle_published_availability = {}
    if publish_fails:
        service.redis_service.publish.side_effect = ConnectionError("redis down")
    service._pod_states_capped_for_spec = lambda result, extra: None
    monkeypatch.setattr("services.machine_spec_publisher.settings.DRY_RUN", False)
    node, unchecked = _result([SSH]), _result(None)

    await service.publish_machine_specs(
        [node, unchecked], "hk", "ck", is_whole_miner_batch=whole_batch, remember_availability=express
    )

    expected = {("hk", str(node.executor_info.uuid).lower()): [SSH]} if recorded else {}
    assert service.cycle_published_availability == expected


def _publisher(monkeypatch, receivers: int, remembered: list[dict]) -> tuple[MachineSpecPublisher, JobResult]:
    service = MachineSpecPublisher(AsyncMock())
    service.redis_service.publish.return_value = receivers
    service._pod_states_capped_for_spec = lambda result, extra: None
    monkeypatch.setattr("services.machine_spec_publisher.settings.DRY_RUN", False)
    node = _result([GPU_LOST])
    service.cycle_published_availability = {("hk", str(node.executor_info.uuid).lower()): remembered}
    return service, node


@pytest.mark.asyncio
async def test_a_list_no_connector_received_forgets_the_remembered_one(monkeypatch):
    # review 4523252153: PUBLISH succeeds with no subscriber, so the backend may still hold the GPU_LOST it cleared
    service, node = _publisher(monkeypatch, receivers=0, remembered=[GPU_LOST])
    node.availability_errors = []

    await service.publish_machine_specs([node], "hk", "ck", is_whole_miner_batch=False, remember_availability=True)

    assert service.cycle_published_availability == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(("published_early", "kept"), [(False, False), (True, True)])
async def test_a_partial_finding_forgets_the_remembered_list_unless_it_is_the_early_publish(
    monkeypatch, published_early, kept
):
    # review 4523252162: a session-lost GPU_LOST merges into the backend's list, so a remembered [] is stale and
    # would relist the node on the outage restore; the early unreachable publish is the one the restore undoes
    service, node = _publisher(monkeypatch, receivers=1, remembered=[])

    await service.publish_machine_specs(
        [node], "hk", "ck", is_whole_miner_batch=False, published_early=published_early
    )

    assert bool(service.cycle_published_availability) is kept


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("remembered", "recorded"),
    [
        # the backend keeps the codes a partial report lacks, so the restore must put them back too
        ([BY_MINER, GPU_LOST], [GPU_LOST, BY_MINER]),
        # a partial report on a list this process never recorded: the backend's list is unknown
        (None, None),
    ],
    ids=["merged", "unknown"],
)
async def test_a_partial_report_records_the_backends_merged_list(monkeypatch, remembered, recorded):
    service, node = _publisher(monkeypatch, receivers=1, remembered=remembered)
    if remembered is None:
        service.cycle_published_availability = {}
    node.validation_event = ValidationEvent(
        event="pod unread",
        reason_code="GPU_LOST_POD_UNREAD",
        severity="error",
        impact="x",
        check_id="x",
        what_we_saw={},
        context={},
        when=datetime(2026, 12, 12, tzinfo=UTC),
    )

    await service.publish_machine_specs([node], "hk", "ck", is_whole_miner_batch=True)

    assert service.cycle_published_availability.get(("hk", str(node.executor_info.uuid).lower())) == recorded


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("attested", "whitelist", "errors"),
    [(False, False, []), (True, False, []), (True, False, [SSH]), (True, True, [])],
    ids=["after-restart", "attested", "attested-with-ssh-error", "whitelisted"],
)
async def test_a_run_without_the_released_image_publishes_its_own_errors(monkeypatch, attested, whitelist, errors):
    # the backend keeps the image hold itself, so the run's own list goes out and a recovered SSH failure clears
    from services.task.checks.executor_image import ExecutorImageCheck
    from tests.helpers import build_context_config, build_state, make_context
    from tests.test_failed_check_availability import _create_task, _service as _task_service

    monkeypatch.setattr("services.machine_spec_publisher.settings.ENABLE_ATTESTATION_WHITELIST", whitelist)
    context = make_context(
        tdx_attestation_passed=attested,
        config=build_context_config(executor_image_snapshot=None),
        state=build_state(specs={}, rented_data=SimpleNamespace(executors={})),
    )
    skipped = (await ExecutorImageCheck().run(context)).event
    node = await _create_task(_task_service(pipeline_run=(True, [skipped], MagicMock(success=True))))
    node.tdx_attestation_passed = attested
    node.spec = {"tdx_attestation_passed": attested}
    node.availability_errors.extend(errors)
    service, _ = _publisher(monkeypatch, receivers=1, remembered=[])
    image = {"reason_code": "VERIFICATION_FAILED", "what_we_saw": {"failed_reason": "EXECUTOR_IMAGE_UNOFFICIAL"}}
    key = ("hk", str(node.executor_info.uuid).lower())
    service.cycle_published_availability = {key: [image, BY_MINER]} if attested else {}

    await service.publish_machine_specs([node], "hk", "ck", is_whole_miner_batch=True)

    sent = service.redis_service.publish.await_args[0][1]
    keep = attested and not whitelist
    assert sent["specs"]["tdx_attestation_passed"] is attested
    assert sent["tdx_attestation_passed"] is (None if keep else attested)
    assert sent["executor_image"] is None and sent["availability_errors"] == errors
    assert service.cycle_published_availability[key] == ([*errors, image] if keep else errors)


OLD, NEW = "sha256:" + "a" * 64, "sha256:" + "b" * 64


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("registry", "published"),
    [(OLD, True), (NEW, False), (None, True), (RuntimeError("registry down"), True)],
    ids=["no-push", "push-mid-cycle", "registry-no-answer", "registry-error"],
)
async def test_a_push_mid_cycle_holds_the_early_publish_for_the_rollout_withhold(monkeypatch, registry, published):
    """DAH-6951: a push landing mid-cycle opens a rollout window at this cycle's end, which withholds an unreachable
    verdict; an early publish would already have hidden the node. Such a node is held for the cycle end, which
    publishes it only if its verdict stands. With the registry where it was at cycle start, it goes early as before;
    an unreadable registry opens no window at the cycle end either, so it goes early too (r262)."""
    from services.executor_rollout import RolloutWindow, withhold_rollout_verdicts

    reads = AsyncMock(side_effect=registry) if isinstance(registry, Exception) else AsyncMock(return_value=registry)
    monkeypatch.setattr("services.miner_service.fetch_executor_image_digest", reads)
    candidate = _result([SSH])
    candidate.failure_reason_code = "EXECUTOR_SSH_UNREACHABLE"
    service = _service(RunningOutageTally(BATCH, rollout_digest=OLD))

    await service.publish_unreachable_early(_job(_healthy(9) + [candidate]))
    assert service.spec_publisher.publish_machine_specs.await_count == (1 if published else 0)

    if registry == NEW:
        # the cycle end opens the window and withholds the held node: it is never published this cycle
        window = RolloutWindow(
            digest=NEW, previous_digest=OLD, started_at=None, opened_job_block=7500, cycles_seen=1, grace_cycles=2
        )
        _, withheld = withhold_rollout_verdicts({"miner-hotkey": [candidate]}, window, 7500)
        assert [w.result for w in withheld] == [candidate]
        # a seen push holds the rest of the cycle without asking the registry again
        await service.publish_unreachable_early(_job([_result([SSH])]))
        service.spec_publisher.publish_machine_specs.assert_not_awaited()
        reads.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_push_after_an_earlier_read_still_holds_a_later_early_publish(monkeypatch):
    """DAH-6951: each early publish reads the registry itself; a push seen after an earlier publish's read holds
    every later early publish of the cycle."""
    reads = AsyncMock(side_effect=[OLD, NEW])
    monkeypatch.setattr("services.miner_service.fetch_executor_image_digest", reads)
    service = _service(RunningOutageTally(BATCH, rollout_digest=OLD))

    await service.publish_unreachable_early(_job(_healthy(9) + [_result([SSH])]))
    await service.publish_unreachable_early(_job([_result([SSH])]))
    await service.publish_unreachable_early(_job([_result([SSH])]))

    assert reads.await_count == 2 and service.spec_publisher.publish_machine_specs.await_count == 1


@pytest.mark.asyncio
async def test_an_older_registry_read_finishing_last_never_clears_a_seen_push(monkeypatch):
    """Two early publishes read the registry at once; the older read (from before the push) finishes after the newer
    one saw it. The seen push still holds the rest of the cycle."""
    older_done = asyncio.Event()

    async def read():
        if reads.await_count == 1:
            await older_done.wait()
            return OLD
        return NEW

    reads = AsyncMock(side_effect=read)
    monkeypatch.setattr("services.miner_service.fetch_executor_image_digest", reads)
    tally = RunningOutageTally(BATCH, rollout_digest=OLD)

    older = asyncio.ensure_future(MinerService.rollout_window_may_open(tally))
    await asyncio.sleep(0)
    assert await MinerService.rollout_window_may_open(tally) is True
    older_done.set()
    await older

    assert tally.rollout_began is True and await MinerService.rollout_window_may_open(tally) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("error", ["connection", "read_changed"])
async def test_a_run_whose_reset_is_held_waits_for_the_cycle_end_where_a_failed_reset_withholds_it(error):
    """DAH-6951: a run whose verified-job reset is still held is not published early; the cycle end decides the reset
    first, and a reset Redis refuses withholds the run (VALIDATOR_REDIS_UNAVAILABLE), so the node was never hidden
    on a verdict the cycle then withholds. A run with nothing held goes early as before."""
    import redis.exceptions

    from services.executor_rollout import RolloutWindow
    from services.task.models import VALIDATOR_REDIS_UNAVAILABLE
    from services.task.service import HeldReset

    held_run, other = _result([SSH]), _result([SSH])
    held = HeldReset(str(held_run.executor_info.uuid), {"miner_hotkey": "miner-hotkey"}, held_run)
    service = _service(RunningOutageTally(BATCH), held_resets={BATCH: [held]})

    await service.publish_unreachable_early(_job(_healthy(9) + [held_run, other]))
    [(published, *_), _] = service.spec_publisher.publish_machine_specs.await_args
    assert published == [other]

    from services.redis_service import ReadChanged

    # a reset whose watched write kept aborting past its retries is withheld like one Redis refused
    exc = redis.exceptions.ConnectionError() if error == "connection" else ReadChanged("5 commits aborted")
    redis_service = MagicMock(clear_verified_job_info=AsyncMock(side_effect=exc))
    rollout = WaveRollout(MagicMock(redis_service=redis_service), SimpleNamespace(take_held_resets=lambda batch: [held]), {})
    window = RolloutWindow(digest=OLD, previous_digest=None, started_at=None, opened_job_block=None, cycles_seen=0,
                           grace_cycles=2)
    await rollout.send_held_verified_job_resets(BATCH, window, 7500)
    assert held_run.failure_reason_code == VALIDATOR_REDIS_UNAVAILABLE


@pytest.mark.parametrize(
    ("opened_job_block", "cycles_seen", "may_open"),
    [(None, 0, True), (7500, 1, False), (7500, 3, False), (7500, 4, True)],
    ids=["never-opened", "inside-the-window", "first-uncovered-cycle", "one-uncovered-cycle-published"],
)
def test_the_early_publish_holds_only_when_a_push_can_open_a_window(opened_job_block, cycles_seen, may_open):
    """DAH-6951: the cycle gives the tally a digest to compare with only when the tracker would open a window on a
    push now (grace_cycles 2); otherwise a digest change cannot withhold anything and the early publish goes on."""
    from services.executor_rollout import RolloutWindow

    window = RolloutWindow(
        digest=OLD, previous_digest=None, started_at=None, opened_job_block=opened_job_block,
        cycles_seen=cycles_seen, grace_cycles=2,
    )
    assert window.a_new_window_may_open() is may_open


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "slow", ["publish_gpu_set_changes", "publish_new_executors_at_pass", "publish_unreachable_early"]
)
async def test_the_early_publish_runs_off_the_miner_jobs_path(slow):
    """DAH-6951: a wave job returns its results without waiting for its early publishes (Redis, the registry); the
    cycle end stops one still running, since it publishes every node itself. The wave asks for held resets."""
    blocked = asyncio.Event()

    async def publish(job):
        await blocked.wait()

    job = _job([_result([SSH])])
    miner_service = SimpleNamespace(
        request_job_to_miner=AsyncMock(return_value=job),
        publish_gpu_set_changes=AsyncMock(),
        publish_new_executors_at_pass=AsyncMock(),
        publish_unreachable_early=AsyncMock(),
        wave_results=WaveNodeResults({}),
    )
    setattr(miner_service, slow, publish)

    wave = MinerWave(miner_service, {})

    assert await asyncio.wait_for(wave.request_wave_job(payload="p"), timeout=1) is job
    miner_service.request_job_to_miner.assert_awaited_once_with(payload="p", hold_rollout_resets=True)
    [running] = wave.early_publishes
    await asyncio.sleep(0)
    await wave.collect_results({}, SimpleNamespace(inputs=SimpleNamespace(job_batch_id=BATCH), miners=[]))
    assert running.cancelled() and not wave.early_publishes


def test_dah8541_a_list_holding_only_a_hold_taken_once_free_is_not_published_early():
    """Review: a node rented mid-cycle sent only the marked entry; published early, it replaced the stored holds
    before the cycle-end silencer could keep them."""
    marked = {"reason_code": "VERIFICATION_FAILED", "applies_when_free": True}
    tally = RunningOutageTally(BATCH)
    deferred, failing = _result([marked]), _result([SSH])

    published = tally.add([deferred, failing] + [_result([], passed=True) for _ in range(8)], "miner-hotkey")

    assert published == [failing]


@pytest.mark.parametrize("is_newer_unreachable", [True, False])
def test_dah8886_an_older_reading_of_a_node_never_replaces_a_newer_one(is_newer_unreachable):
    tally = RunningOutageTally(BATCH)
    tally.add(_healthy(9), "miner-hotkey")
    newer = _result([SSH] if is_newer_unreachable else [], passed=not is_newer_unreachable)
    older = _result([] if is_newer_unreachable else [SSH], passed=is_newer_unreachable)
    older.executor_info = newer.executor_info
    older.run_id, newer.run_id = 1, 2

    tally.add([newer], "miner-hotkey")
    published = tally.add([older], "miner-hotkey")

    assert published == []
    assert tally.unreachable_count == int(is_newer_unreachable)
    assert tally.checked_count == 10
