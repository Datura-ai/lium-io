"""DAH-3405: an executor that fails during a known executor-image rollout gets no verdict, not a 0.

11 Sep 2026 07:50–08:00Z: executor-v1.126 was pushed mid-cycle, watchtower recreated the executor
containers under the validator's SSH sessions, and the cycle read the fleet as 168 transport-unreachable,
51 scrape-failed, 50 insufficient-ports and 70 EXECUTOR_IMAGE_OUTDATED rows (Rustam's cycle log; tsdb:
506 of 514 executors at 0). Each test below names the regression that would bring one of those zeros back.
"""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import asyncssh
import pytest
from core.validator import Validator
from core.wave_rollout import WaveRollout
from core.wave_publisher import WavePublisher
from datura.requests.miner_requests import ExecutorSSHInfo
from services.executor_rollout import (
    PREVIOUS_RELEASE_CURRENT_CYCLES,
    ROLLOUT_FAILURE_REASONS,
    ExecutorRolloutTracker,
    RolloutWindow,
    WithheldVerdict,
    rollout_grace_reason,
    session_kept_hotkeys,
    withhold_rollout_verdicts,
)
from protocol.vc_protocol.validator_requests import ContainerState, PodContainerState, PodSshObservation, PodSshResult
from services.machine_spec_publisher import MachineSpecPublisher
from services.miner_service import MinerService
from services.task.models import JobResult


OLD = "sha256:" + "a" * 64
NEW = "sha256:" + "b" * 64
T0 = datetime(2026, 9, 11, 7, 50, tzinfo=UTC)
BPC = 75  # blocks per cycle, what BLOCKS_FOR_JOB is in production
J0 = 7500  # job block of the cycle in which the change is seen
J1, J2 = J0 + BPC, J0 + 2 * BPC


class _FakeRedis:
    """The two RedisService calls the tracker makes, over a dict that outlives a tracker."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.store[key] = value

    async def publish(self, channel: str, message: dict) -> None:
        pass


def _tracker(redis: _FakeRedis, grace_cycles: int = 2) -> ExecutorRolloutTracker:
    return ExecutorRolloutTracker(redis_service=redis, grace_cycles=grace_cycles)


def _open_window(cycles_seen: int = 1, grace_cycles: int = 2) -> RolloutWindow:
    """The window as the tracker reports it in the cycle the change was seen (cycles_seen=1)."""
    return RolloutWindow(
        digest=NEW,
        previous_digest=OLD,
        started_at=T0,
        opened_job_block=J0,
        cycles_seen=cycles_seen,
        grace_cycles=grace_cycles,
    )


def _executor(uuid: str) -> ExecutorSSHInfo:
    return ExecutorSSHInfo(
        uuid=uuid,
        address="203.0.113.5",
        port=8080,
        ssh_username="root",
        ssh_port=2200,
        python_path="/usr/bin/python3",
        root_dir="/root/app",
    )


def _failed(
    uuid: str,
    reason: str | None,
    *,
    observed_digest: str | None = None,
    image_status: str | None = None,
) -> JobResult:
    """A result the way TaskService builds one for a run that ended without a score."""
    spec = None
    report = None
    if observed_digest is not None or image_status is not None:
        spec = {
            "docker": {
                "container_id": "c1",
                "containers": [{"container_id": "c1", "name": "executor-executor-1", "digest": observed_digest}],
            }
        }
    if image_status is not None:
        report = {
            "status": image_status,
            "observed_digest": observed_digest,
            "expected_ref": "daturaai/compute-subnet-executor:latest",
            "expected_digest": NEW,
        }
    return JobResult(
        spec=spec,
        executor_info=_executor(uuid),
        score=0,
        job_score=0,
        job_batch_id="batch-1",
        log_status="error",
        log_text="x",
        failure_reason_code=reason,
        executor_image_report=report,
    )


def _scored(uuid: str) -> JobResult:
    return JobResult(
        spec={},
        executor_info=_executor(uuid),
        score=1.0,
        job_score=1.0,
        job_batch_id="batch-1",
        log_status="info",
        log_text="ok",
        gpu_model="H100",
        gpu_count=8,
    )


# --- the tracker: when is a rollout "known"? -------------------------------------------------


@pytest.mark.asyncio
async def test_a_digest_change_opens_the_window_and_the_first_digest_does_not() -> None:
    """Regression: a window on the first digest a fresh Redis sees would grace every failure
    after each redeploy; no window on a change would zero the fleet again on the next release."""
    redis = _FakeRedis()
    tracker = _tracker(redis)

    first = await tracker.observe(OLD, J0 - BPC, now=T0)
    assert first.covers(J0 - BPC) is False
    assert first.digest == OLD

    unchanged = await tracker.observe(OLD, J0 - BPC, now=T0 + timedelta(minutes=15))
    assert unchanged.covers(J0 - BPC) is False
    assert unchanged.opened_job_block is None

    opened = await tracker.observe(NEW, J0, now=T0 + timedelta(minutes=20))
    assert opened.digest == NEW
    assert opened.previous_digest == OLD
    assert opened.started_at == T0 + timedelta(minutes=20)
    assert opened.opened_job_block == J0
    assert opened.covers(J0) is True


# --- the classifier: which results does a rollout explain? ------------------------------------


def test_the_same_failure_after_the_window_is_a_zero_as_today() -> None:
    """Regression: a window with no end turns every unreachable node into "no verdict" forever."""
    unreachable = _failed("node-1", "EXECUTOR_SSH_UNREACHABLE")
    third_cycle = _open_window(cycles_seen=3)

    kept, withheld = withhold_rollout_verdicts({"5Miner": [unreachable]}, third_cycle, J2)

    assert kept == {"5Miner": [unreachable]}
    assert withheld == []


def test_a_failure_the_rollout_does_not_explain_stands() -> None:
    """Regression: the window becoming a blanket amnesty — too many GPUs or a result with a score
    has nothing to do with a container restart."""
    window = _open_window()
    too_many_gpus = _failed("node-1", "GPU_COUNT_EXCEEDS_MAX")
    unknown_error = _failed("node-2", None)

    assert rollout_grace_reason(too_many_gpus, window, J0) is None
    assert rollout_grace_reason(unknown_error, window, J0) is None
    assert rollout_grace_reason(_scored("node-3"), window, J0) is None


# --- TaskService hands the classifier the reason a run ended on ---------------------------------


class _ShellThatRefusesToConnect:
    def __init__(self, **_: object) -> None:
        pass

    async def __aenter__(self) -> "_ShellThatRefusesToConnect":
        raise asyncssh.Error(code=1, reason="Connection refused")

    async def __aexit__(self, *_: object) -> bool:
        return False


class _ShellThatOpens:
    async def __aenter__(self) -> "_ShellThatOpens":
        return self

    async def __aexit__(self, *_: object) -> bool:
        return False


# --- the cycle: what happens when the tracker itself cannot be read -----------------------------


def _validator_process(tracker: ExecutorRolloutTracker) -> Validator:
    validator_process = Validator.__new__(Validator)
    validator_process.default_extra = {}
    validator_process.miner_service = _miner_service({})
    validator_process.rollout = WaveRollout(tracker, validator_process.miner_service.task_service, {})
    return validator_process


@pytest.mark.asyncio
async def test_a_redis_error_leaves_every_verdict_standing_instead_of_ending_the_cycle() -> None:
    """Regression: the tracker's exception reaching `sync` — the whole cycle is lost to the
    `[sync] Unexpected error` handler (no weights, no publish for anyone) because the grace
    bookkeeping failed. Without Redis the cycle must run as it did before this change."""
    broken = ExecutorRolloutTracker(
        redis_service=MagicMock(get=AsyncMock(side_effect=ConnectionError("down"))), grace_cycles=2
    )
    validator_process = _validator_process(broken)
    unreachable = _failed("node-1", "EXECUTOR_SSH_UNREACHABLE")

    window = await validator_process.rollout.observe_executor_rollout(NEW, J0)
    kept, withheld = withhold_rollout_verdicts({"5Miner": [unreachable]}, window, J0)

    assert window.covers(J0) is False
    assert kept == {"5Miner": [unreachable]}
    assert withheld == []

    # Redis was fine at cycle start and died before the cycle-end observation: the cycle keeps
    # the window it saw at its start instead of dropping every withheld verdict.
    seen_at_start = _open_window()
    assert await validator_process.rollout.observe_executor_rollout(NEW, J0, fallback=seen_at_start) is seen_at_start


def test_an_idle_node_the_miner_cannot_reach_during_the_rollout_gets_the_rented_twins_grace() -> None:
    """Regression: EXECUTOR_UNREACHABLE_BY_MINER outside the set, so a rollout scored every
    restarting idle node 0 while the rented ones (RENTED_EXECUTOR_NOT_LISTED) were withheld."""
    still_on_old = _failed("node-2", "EXECUTOR_UNREACHABLE_BY_MINER", observed_digest=OLD)

    assert "EXECUTOR_UNREACHABLE_BY_MINER" in ROLLOUT_FAILURE_REASONS
    assert rollout_grace_reason(still_on_old, _open_window(), J1) == "EXECUTOR_UNREACHABLE_BY_MINER"


# --- DAH-5718: the validator's own session closed during the port check --------------------------


def _session_lost(uuid: str, availability_errors: list[dict] | None) -> JobResult:
    result = _failed(uuid, "EXECUTOR_TRANSPORT_UNREACHABLE", observed_digest=OLD)
    result.session_lost_in_port_check = True
    result.availability_errors = availability_errors
    return result


def _miner_service(published: dict[tuple[str, str], list[dict]]) -> MinerService:
    service = MinerService.__new__(MinerService)
    service.spec_publisher = MachineSpecPublisher(AsyncMock())
    service.spec_publisher.cycle_published_availability = published
    service.spec_publisher.publish_machine_specs = AsyncMock()
    service.task_service = SimpleNamespace(take_held_resets=lambda job_batch_id: [])
    return service


GPU_FINDING = {"reason_code": "GPU_MEMORY_HEALTH_FAILED"}
STORED_HOLD = {"reason_code": "GPU_LOST"}


@pytest.mark.asyncio
@pytest.mark.parametrize("in_rollout", [False, True])
@pytest.mark.parametrize("findings", [None, [GPU_FINDING]])
async def test_a_session_lost_in_the_port_check_is_unscored_and_publishes_only_its_findings(in_rollout, findings):
    """Reviews 4469140353 / 4469140371 / 4469140385: outside a rollout the lost session scored 0; inside one the
    rollout withheld an earlier GPU finding with it; a [] cleared the stored hold. Now the result is out of
    scoring either way, and only a finding the finished checks made is published, alone: the backend merges it by
    reason code. Review 4510532986: the cached GPU_LOST may be stale (an express recheck cleared it), so it is not
    added back."""
    tracker = _tracker(_FakeRedis())
    validator_process = _validator_process(tracker)
    window = _open_window() if in_rollout else MagicMock(covers=lambda _: False)
    validator_process.miner_service = _miner_service({("5Miner", "node-1"): [STORED_HOLD]})
    lost = _session_lost("node-1", findings)
    healthy = _scored("node-2")

    kept, withheld = await validator_process.rollout.withhold_verdicts_for_rollout(
        {"5Miner": [lost, healthy]}, J0, "batch-1", window
    )
    await WavePublisher(validator_process.miner_service.spec_publisher, {}).publish_session_lost_findings(withheld, {"5Miner": "5Cold"})

    assert kept == {"5Miner": [healthy]}  # what IncentiveFactory scores
    assert [w.result for w in withheld] == [lost]
    publish = validator_process.miner_service.spec_publisher.publish_machine_specs
    if findings is None:
        publish.assert_not_awaited()
    else:
        publish.assert_awaited_once_with([lost], "5Miner", "5Cold", is_whole_miner_batch=False)
        assert lost.availability_errors == [GPU_FINDING]
        assert lost.scored_at is None


@pytest.mark.asyncio
@pytest.mark.parametrize("probe", [PodSshResult.TIMEOUT, PodSshResult.BANNER])
async def test_a_session_lost_with_no_finding_still_publishes_the_pod_ssh_observations(probe):
    """Review 4470167895: withholding the result dropped the rented pod's SSH observations, so billing could not
    tell a silent pod (TIMEOUT) and kept charging. They go out on the unscored result, the stored reasons untouched."""
    validator_process = _validator_process(_tracker(_FakeRedis()))
    validator_process.miner_service = _miner_service({})
    lost = _session_lost("node-1", None)
    observations = [PodSshObservation(pod_id="pod-1", result=probe)]

    await WavePublisher(validator_process.miner_service.spec_publisher, {}).publish_session_lost_findings(
        [WithheldVerdict(miner_hotkey="5Miner", result=lost)], {"5Miner": "5Cold"}, {"node-1": observations}
    )

    validator_process.miner_service.spec_publisher.publish_machine_specs.assert_awaited_once_with(
        [lost], "5Miner", "5Cold", is_whole_miner_batch=False
    )
    assert lost.pod_ssh == observations
    assert lost.availability_errors is None  # None leaves the backend's stored reasons alone
    assert lost.scored_at is None


@pytest.mark.asyncio
async def test_a_session_lost_with_only_a_reaped_pod_state_still_publishes_it():
    """Review 4482976707: the stale cleanup ran before the port check and reaped a container; with no finding and
    no pod SSH observation that state was dropped, so the backend never learnt the container is gone."""
    validator_process = _validator_process(_tracker(_FakeRedis()))
    validator_process.miner_service = _miner_service({})
    lost = _session_lost("node-1", None)
    reaped = PodContainerState(pod_id="orphan-1", container_state=ContainerState.REAPED, observed_at=datetime.now(UTC))
    lost.pod_states = [reaped]

    await WavePublisher(validator_process.miner_service.spec_publisher, {}).publish_session_lost_findings(
        [WithheldVerdict(miner_hotkey="5Miner", result=lost)], {"5Miner": "5Cold"}
    )

    validator_process.miner_service.spec_publisher.publish_machine_specs.assert_awaited_once_with(
        [lost], "5Miner", "5Cold", is_whole_miner_batch=False
    )
    assert lost.pod_states == [reaped] and lost.availability_errors is None


@pytest.mark.asyncio
async def test_a_withheld_verdict_still_delivers_its_pod_states_and_no_spec():
    """DAH-7816 review: a rental probe held for the cycle-end read (a rental since the snapshot) read the containers of
    the pods the backend is deleting, and the withheld result took those states with it, so the backend never learnt
    a container was gone. They go out in the PodStatesReport alone; no spec, so the verdict stays withheld."""
    validator_process = _validator_process(_tracker(_FakeRedis()))
    validator_process.miner_service = _miner_service({})
    held = _scored("node-1")
    observed_at = datetime.now(UTC)
    held.pod_states = [
        PodContainerState(pod_id="pod-gone", container_state=ContainerState.ABSENT, observed_at=observed_at),
        PodContainerState(pod_id="pod-still", container_state=ContainerState.RUNNING, observed_at=observed_at),
    ]
    quiet = _scored("node-2")

    await WavePublisher(validator_process.miner_service.spec_publisher, {}).publish_withheld_pod_states(
        [WithheldVerdict(miner_hotkey="5Miner", result=held), WithheldVerdict(miner_hotkey="5Miner", result=quiet)]
    )

    publish = validator_process.miner_service.spec_publisher.redis_service.publish
    assert [call.args[0] for call in publish.await_args_list] == ["POD_STATES_CHANNEL"]
    sent = publish.await_args.args[1]
    assert sent["miner_hotkey"] == "5Miner" and sent["executor_uuid"] == held.executor_info.uuid
    states = {s["pod_id"]: s["container_state"] for s in sent["pod_states"]}
    assert states == {"pod-gone": "absent", "pod-still": "running"}
    validator_process.miner_service.spec_publisher.publish_machine_specs.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("findings", [None, []])
async def test_pod_ssh_only_with_an_unknown_earlier_list_erases_nothing(findings):
    """Review 4472994399: with no finding and only pod SSH observations, availability_errors goes out None, so the
    backend leaves its stored reasons alone even when the validator does not know them."""
    validator_process = _validator_process(_tracker(_FakeRedis()))
    validator_process.miner_service = _miner_service({})
    lost = _session_lost("node-1", findings)
    observations = [PodSshObservation(pod_id="pod-1", result=PodSshResult.TIMEOUT)]

    await WavePublisher(validator_process.miner_service.spec_publisher, {}).publish_session_lost_findings(
        [WithheldVerdict(miner_hotkey="5Miner", result=lost)], {"5Miner": "5Cold"}, {"node-1": observations}
    )

    assert lost.availability_errors is None
    validator_process.miner_service.spec_publisher.publish_machine_specs.assert_awaited_once_with(
        [lost], "5Miner", "5Cold", is_whole_miner_batch=False
    )


def test_a_miner_whose_only_withheld_result_is_a_lost_session_gets_no_eligibility_floor():
    """Review 4469609776: a miner that closes SSH in every port check must not stay active (eligibility floor)."""
    withheld = [
        WithheldVerdict(miner_hotkey="5Closer", result=_session_lost("node-1", None)),
        WithheldVerdict(miner_hotkey="5Rollout", result=_failed("node-2", "EXECUTOR_TRANSPORT_UNREACHABLE")),
    ]

    assert session_kept_hotkeys(withheld) == {"5Rollout"}


def test_an_ssh_drop_under_the_port_probe_during_the_rollout_is_withheld() -> None:
    """DAH-5981: PortCountCheck fails PORT_VERIFY_FAILED, not INSUFFICIENT_PORTS, when the connection dropped;
    watchtower recreating the executor under the probe must keep the grace INSUFFICIENT_PORTS had."""
    still_on_old = _failed("node-3", "PORT_VERIFY_FAILED", observed_digest=OLD)

    assert rollout_grace_reason(still_on_old, _open_window(), J1) == "PORT_VERIFY_FAILED"


# --- DAH-6560/DAH-6845: the release just replaced reads CURRENT for PREVIOUS_RELEASE_CURRENT_CYCLES ---------------------------

NEWER = "sha256:" + "d" * 64
G = 16  # DAH-6845: written out, so a constant set back to 8 fails the tests below


def test_the_previous_release_reads_current_for_16_cycles() -> None:
    assert PREVIOUS_RELEASE_CURRENT_CYCLES == G


@pytest.mark.asyncio
async def test_the_previous_release_reads_current_through_its_grace_and_the_verdict_window_stays_at_2() -> None:
    """Regression: the OUTDATED card ended with the 2-cycle verdict window, while 4-31 nodes per release
    were still on the previous image then; withholding verdicts longer would trip the 1-hour inactive sweep."""
    tracker = _tracker(_FakeRedis())
    await tracker.observe(OLD, J0 - BPC, now=T0)

    seen = []
    for cycle in range(1, G + 2):  # the cycle the change is seen is cycle 1
        window = await tracker.observe(NEW, J0 + (cycle - 1) * BPC, now=T0)
        job_block = J0 + (cycle - 1) * BPC
        seen.append((cycle, window.previous_reads_current(job_block), window.covers(job_block)))

    assert seen == [(c, c <= G, c <= 2) for c in range(1, G + 2)]


@pytest.mark.asyncio
@pytest.mark.parametrize("push", [3, 5])
async def test_a_second_release_inside_the_grace_gives_its_previous_release_a_fresh_grace(push) -> None:
    tracker = _tracker(_FakeRedis())
    await tracker.observe(OLD, J0 - BPC, now=T0)
    for cycle in range(1, push):
        await tracker.observe(NEW, J0 + (cycle - 1) * BPC, now=T0)

    seen = []
    for cycle in range(push, push + G + 1):  # NEWER is pushed in cycle `push`, its own cycle 1
        window = await tracker.observe(NEWER, J0 + (cycle - 1) * BPC, now=T0)
        job_block = J0 + (cycle - 1) * BPC
        seen.append((cycle, window.previous_digest, window.previous_reads_current(job_block), window.covers(job_block)))

    # NEW, the release just replaced, reads CURRENT for G cycles from the push; the verdict window keeps its
    # own rules: not reopened in cycle 3 (no uncovered cycle has published yet), a fresh 2 cycles in cycle 5
    reopened = push >= 5
    assert seen == [(c, NEW, c < push + G, reopened and c < push + 2) for c in range(push, push + G + 1)]


@pytest.mark.asyncio
async def test_a_second_release_keeps_the_release_before_it_current_through_its_own_grace() -> None:
    """Regression (18 Nov): v1.188 then v1.189 two cycles apart; nodes still on v1.187 read OUTDATED in
    the cycle v1.189 was seen, because only the release just replaced kept its grace."""
    tracker = _tracker(_FakeRedis())
    await tracker.observe(OLD, J0 - BPC, now=T0)
    await tracker.observe(NEW, J0, now=T0)  # OLD replaced: OLD's cycle 1
    await tracker.observe(NEW, J0 + BPC, now=T0)

    seen = []
    for cycle in range(3, G + 4):  # NEWER pushed in cycle 3
        job_block = J0 + (cycle - 1) * BPC
        window = await tracker.observe(NEWER, job_block, now=T0)
        seen.append((cycle, OLD in window.earlier_reading_current(job_block), window.previous_reads_current(job_block)))

    # OLD: its own G cycles counted from cycle 1; NEW (now previous): G cycles from cycle 3
    assert seen == [(c, c <= G, c <= G + 2) for c in range(3, G + 4)]


@pytest.mark.asyncio
async def test_a_rollback_to_an_earlier_release_drops_it_from_the_earlier_list() -> None:
    tracker = _tracker(_FakeRedis())
    await tracker.observe(OLD, J0 - BPC, now=T0)
    await tracker.observe(NEW, J0, now=T0)
    await tracker.observe(NEWER, J0 + BPC, now=T0)
    window = await tracker.observe(OLD, J0 + 2 * BPC, now=T0)  # rollback: OLD is current again

    assert window.digest == OLD
    assert window.previous_digest == NEWER
    assert window.earlier_reading_current(J0 + 2 * BPC) == (NEW,)


def test_a_withheld_verdict_log_says_whether_the_node_was_rented(caplog) -> None:
    # Arrange
    rented = _failed("node-3", "RENTED_EXECUTOR_NOT_LISTED", observed_digest=OLD).model_copy(update={"is_rented": True})

    # Act
    with caplog.at_level("WARNING", logger="services.executor_rollout"):
        withhold_rollout_verdicts({"miner-a": [rented]}, _open_window(), J1)

    # Assert
    [record] = [r for r in caplog.records if "[rollout-grace]" in r.getMessage()]
    assert record.msg.extra["is_rented"] is True
