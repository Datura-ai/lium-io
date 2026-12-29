"""DAH-3110: a card NVML reports broken (uncorrected ECC, pending/failed row remap, recovery
action) fails the node like a GPU ban, on rented and idle nodes alike; a live rental is kept."""

import json
import subprocess
import sys
from unittest.mock import AsyncMock, MagicMock

import pytest
from neurons.validators.src.services.task import pipeline_factory
from neurons.validators.src.services.task.availability import (
    AvailabilityErrorCode,
    availability_errors,
    silence_availability_errors_on_our_own_outage,
)
from neurons.validators.src.services.task.checks.gpu_fault_probe import (
    PROBE_JSON_MARKER,
    probe_source,
)
from neurons.validators.src.services.task.checks.gpu_memory_health import GpuMemoryHealthCheck
from neurons.validators.src.services.task.messages import GpuMemoryHealthMessages as Msg
from neurons.validators.src.services.task.pipeline import Pipeline
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse, RentedPod

from core.config import settings
from services.task.models import JobResult
from tests.helpers import default_executor
from tests.test_gpu_fault_probe_check import FakeRunner, _probe_namespace, make_ctx

PROBE_SOURCE = probe_source()

# a card seen on a rented 8x RTX PRO 6000 node, 14 Oct: 1 uncorrectable DRAM ECC error, a pending
# row remap and "Drain and Reset" as the recovery action
BROKEN = {
    "index": 2,
    "uuid": "GPU-2",
    "ecc_uncorrected": 1,
    "remapped_rows": [0, 1, 1, 0],
    "recovery_action": 4,
}
HEALTHY = {
    "index": 0,
    "uuid": "GPU-0",
    "ecc_uncorrected": 0,
    "remapped_rows": [0, 0, 0, 0],
    "recovery_action": 0,
}


def _report(status: str, **extra) -> str:
    return PROBE_JSON_MARKER + " " + json.dumps({"status": status, **extra}) + "\n"


def test_the_standing_faults_of_a_broken_card_are_each_flagged():
    nvml_health = _probe_namespace("nvml_health", "RECOVERY_ACTIONS")["nvml_health"]

    flags, warnings = nvml_health({"available": True, "gpus": [HEALTHY, BROKEN]})

    assert flags == [
        "gpu 2 (GPU-2): 1 uncorrected ECC error(s) since the driver loaded",
        "gpu 2 (GPU-2): row remap pending (needs a GPU reset)",
        "gpu 2 (GPU-2): NVML recovery action DRAIN_AND_RESET required",
    ]
    assert warnings == []


@pytest.mark.parametrize(
    "gpu, failed",
    [
        # pending only from correctable rows: the card still works (review)
        ({"ecc_uncorrected": 0, "remapped_rows": [3, 0, 1, 0], "recovery_action": 0}, False),
        ({"ecc_uncorrected": 0, "remapped_rows": [0, 2, 1, 0], "recovery_action": 0}, True),
        ({"ecc_uncorrected": 0, "remapped_rows": [0, 0, 0, 0], "recovery_action": 1}, False),
        ({"ecc_uncorrected": 2, "remapped_rows": [0, 0, 0, 0], "recovery_action": 1}, True),
        ({"ecc_uncorrected": 0, "remapped_rows": [3, 0, 0, 1], "recovery_action": 0}, True),
    ],
)
def test_pending_remap_or_recovery_action_fails_only_with_uncorrectable_errors(gpu, failed):
    nvml_health = _probe_namespace("nvml_health", "RECOVERY_ACTIONS")["nvml_health"]

    flags, warnings = nvml_health(
        {"available": True, "gpus": [{"index": 1, "uuid": "GPU-1", **gpu}]}
    )

    assert (bool(flags), bool(warnings)) == (failed, not failed)


def test_a_card_whose_reads_are_not_supported_is_not_flagged():
    nvml_health = _probe_namespace("nvml_health", "RECOVERY_ACTIONS")["nvml_health"]
    consumer = {"index": 0, "ecc_uncorrected": None, "remapped_rows": None, "recovery_action": None}

    assert nvml_health({"available": True, "gpus": [consumer]}) == ([], [])


def test_the_snapshot_reads_the_recovery_action_through_field_value_230(monkeypatch):
    # released bindings have no nvmlDeviceGetGpuRecoveryAction; the action is field 230 (review)
    from types import ModuleType, SimpleNamespace

    namespace = _probe_namespace(
        "nvml_snapshot",
        "nvml_recovery_action",
        "NVML_FI_DEV_GET_GPU_RECOVERY_ACTION",
        "NVML_ERROR_RESET_REQUIRED",
        "RECOVERY_ACTION_GPU_RESET",
    )
    asked = []

    def field_values(handle, ids):
        asked.append(ids)
        code = 0 if handle == 0 else 3  # the second card does not support the field
        return [SimpleNamespace(nvmlReturn=code, value=SimpleNamespace(uiVal=4))]

    class NVMLError(Exception):
        pass

    fake = ModuleType("pynvml")
    fake.__dict__.update(
        NVML_SUCCESS=0,
        NVMLError=NVMLError,
        NVML_MEMORY_ERROR_TYPE_UNCORRECTED=1,
        NVML_VOLATILE_ECC=0,
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetCount=lambda: 2,
        nvmlDeviceGetHandleByIndex=lambda i: i,
        nvmlDeviceGetUUID=lambda h: f"GPU-{h}",
        nvmlDeviceGetPciInfo=lambda h: SimpleNamespace(busId=b"0000:01:00.0"),
        nvmlDeviceGetTotalEccErrors=lambda h, kind, counter: 0,
        nvmlDeviceGetRemappedRows=lambda h: (0, 0, 0, 0),
        nvmlDeviceGetFieldValues=field_values,
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake)

    gpus = namespace["nvml_snapshot"]()["gpus"]

    assert [gpu["recovery_action"] for gpu in gpus] == [4, None]
    assert asked == [[230], [230]]


def test_nvml_only_runs_no_cuda_and_always_prints_a_report():
    # no NVML binding here: the mode still prints its marker line and exits 0
    run = subprocess.run(
        [sys.executable, "-I", "-", "--nvml-only"],
        input=PROBE_SOURCE,
        capture_output=True,
        text=True,
        timeout=60,
    )

    line = next(line for line in run.stdout.splitlines() if line.startswith(PROBE_JSON_MARKER))
    report = json.loads(line[len(PROBE_JSON_MARKER) :])
    assert run.returncode == 0
    assert report["status"] in ("ok", "flagged", "error")
    assert "devices" not in report


FLAGS = ["gpu 2 (GPU-2): 1 uncorrected ECC error(s) since the driver loaded"]
CARDS8 = [{**BROKEN, "index": i, "uuid": f"GPU-{i}"} for i in range(8)]


def _flags8(faulty) -> list[str]:
    # three standing faults per card, as nvml_health names them
    return [
        f"gpu {i} (GPU-{i}): {what}"
        for i in faulty
        for what in ("1 uncorrected ECC error(s) since the driver loaded", "row remap failed", "recovery action 4")
    ]


IDLE_RESET = {"clear_verified_job_info": True, "clear_verified_job_unrented_only": True}
RENTED_RESET = {"clear_verified_job_info": True, "clear_verified_job_evidence": {"rented_pod_ids": ["pod-1"]}}


def _live_rental(gpu_uuids: list[str] | None = None) -> RentedExecutorsResponse:
    executor = default_executor()
    return RentedExecutorsResponse(
        executors={
            executor.uuid: RentedExecutor(
                miner_hotkey="miner-hotkey",
                executor_ip_address=executor.address,
                executor_ip_port=str(executor.port),
                pods=[RentedPod(pod_id="pod-1", container_name="pod_p1", gpu_uuids=gpu_uuids)],
            )
        },
        banned_guids=[],
    )


@pytest.mark.asyncio
async def test_a_broken_card_fails_an_idle_node_and_stops_its_pipeline(context_factory):
    runner = FakeRunner(_report("flagged", flags=FLAGS))
    ctx = make_ctx(context_factory, runner)

    result = await GpuMemoryHealthCheck().run(ctx)
    success, _, _ = await Pipeline(checks=[GpuMemoryHealthCheck()], sink=AsyncMock()).run(ctx)

    assert (result.passed, result.fatal, result.event.reason_code) == (
        False,
        True,
        Msg.FAILED.reason,
    )
    assert result.updates == IDLE_RESET
    assert result.event.what_we_saw["flags"] == FLAGS
    assert success is False
    assert runner.calls[0]["cmd"].endswith("-I - --nvml-only")
    assert runner.calls[0]["stdin_text"] == PROBE_SOURCE


@pytest.mark.asyncio
async def test_a_broken_card_under_a_live_rental_fails_without_stopping_verification(
    context_factory,
):
    ctx = make_ctx(
        context_factory, FakeRunner(_report("flagged", flags=FLAGS)), rented_data=_live_rental()
    )

    result = await GpuMemoryHealthCheck().run(ctx)

    assert (result.passed, result.fatal) == (False, False)
    assert result.updates == RENTED_RESET
    # DAH-4683: the backend hides the node and refuses new rentals; the live pod is untouched
    [entry] = availability_errors([result.event])
    assert entry.reason_code == AvailabilityErrorCode.GPU_MEMORY_HEALTH_FAILED
    assert (entry.reach_source, entry.reach_target) == ("validator", "gpu")
    assert entry.what_we_saw["flags"] == FLAGS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gpus, flags, xid_faults, reset",
    [
        ([HEALTHY, BROKEN], FLAGS, [], False),
        ([BROKEN], FLAGS, [], True),
        # a failure that names no card proves no card works
        ([HEALTHY, BROKEN], ["1 uncorrected ECC error(s) since the driver loaded"], [], True),
        # the other card is held for a hardware Xid, so no card works
        ([HEALTHY, BROKEN], FLAGS, ["gpu 0 (GPU-0): new NVRM Xid on a probed GPU: NVRM: Xid (PCI:0000:01:00): 62"], True),
        # 3 flag lines a card: 24 and 21 lines, past the 16-line display cap
        (CARDS8, _flags8(range(8)), [], True),
        (CARDS8, _flags8(range(7)), [], False),
    ],
)
async def test_under_a_live_rental_a_broken_card_resets_only_when_no_card_works(
    context_factory, gpus, flags, xid_faults, reset
):
    stdout = _report("flagged", flags=flags, nvml={"available": True, "gpus": gpus}, xid_faults=xid_faults)
    ctx = make_ctx(context_factory, FakeRunner(stdout), rented_data=_live_rental())

    result = await GpuMemoryHealthCheck().run(ctx)

    assert (result.passed, result.fatal) == (False, False)
    assert result.updates == (RENTED_RESET if reset else {})
    # the node stays hidden from new rentals either way; the renter keeps the rental and pays for it
    [entry] = availability_errors([result.event])
    assert entry.reason_code == AvailabilityErrorCode.GPU_MEMORY_HEALTH_FAILED


def test_broken_gpu_memory_entries_do_not_count_toward_our_own_outage():
    broken = [{"reason_code": "GPU_MEMORY_HEALTH_FAILED", "reach_source": "validator"}]
    results = [JobResult.model_construct(availability_errors=list(broken)) for _ in range(6)]

    assert silence_availability_errors_on_our_own_outage(results) == 0
    assert all(result.availability_errors == broken for result in results)


@pytest.mark.asyncio
async def test_with_enforcement_off_a_broken_card_is_only_flagged(context_factory, monkeypatch):
    monkeypatch.setattr(settings, "GPU_MEMORY_HEALTH_ENFORCEMENT_ENABLED", False)
    runner = FakeRunner(_report("flagged", flags=FLAGS))

    result = await GpuMemoryHealthCheck().run(make_ctx(context_factory, runner))

    assert (result.passed, result.event.reason_code) == (True, Msg.FLAGGED.reason)
    assert availability_errors([result.event]) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stdout, reason, proven",
    [
        (_report("ok", flags=[]), Msg.OK.reason, True),
        (
            _report("ok", flags=[], warnings=["gpu 1 (GPU-1): row remap pending"]),
            Msg.RESET_ADVISED.reason,
            True,
        ),
        (_report("error", flags=[], nvml={"available": False}), Msg.UNKNOWN.reason, False),
        ("no marker", Msg.UNKNOWN.reason, False),
    ],
)
async def test_a_healthy_or_unread_node_passes(context_factory, stdout, reason, proven):
    result = await GpuMemoryHealthCheck().run(make_ctx(context_factory, FakeRunner(stdout)))

    assert (result.passed, result.event.reason_code) == (True, reason)
    # only a read of the cards says the check behind an earlier idle reset now passes
    assert result.updates == ({"idle_check_passed": True} if proven else {})


def test_the_read_runs_before_the_rented_short_circuit_in_every_pipeline():
    for build in (
        pipeline_factory.PipelineFactory.build_checks,
        pipeline_factory.PipelineFactory.build_fast_path_checks,
        pipeline_factory.PipelineFactory.build_dry_run_checks,
    ):
        ids = [check.check_id for check in build()]
        assert ids.index("gpu.validate.memory_health") < ids.index("executor.validate.rented_state")


RESET_REQUIRED = ["gpu 4 (GPU-4): NVML recovery action GPU_RESET required"]


@pytest.mark.asyncio
async def test_a_recovery_action_still_required_cycles_in_a_row_fails_the_rented_node(
    context_factory,
):
    from neurons.validators.src.services.task.checks import gpu_memory_health

    gpu_memory_health._reset_required_streak.clear()
    stdout = _report("ok", flags=[], warnings=RESET_REQUIRED)
    check = GpuMemoryHealthCheck()

    def ctx(out=stdout):
        return make_ctx(context_factory, FakeRunner(out), rented_data=_live_rental())

    limit = gpu_memory_health.RESET_REQUIRED_STREAK_LIMIT
    for _ in range(limit - 1):
        assert (await check.run(ctx())).event.reason_code == Msg.RESET_ADVISED.reason
    # an unread cycle neither counts nor ends the run
    assert (await check.run(ctx("no marker"))).event.reason_code == Msg.UNKNOWN.reason
    result = await check.run(ctx())

    assert (result.passed, result.fatal) == (False, False)
    assert result.updates == RENTED_RESET
    [entry] = availability_errors([result.event])
    assert entry.reason_code == AvailabilityErrorCode.GPU_MEMORY_HEALTH_FAILED
    assert entry.what_we_saw["flags"] == RESET_REQUIRED
    assert entry.what_we_saw["reset_required_streak"] == limit
    # the failure names the reading that failed: a reboot the driver asks for, not ECC (a card without ECC
    # was told to check ECC and row remapping)
    assert "ECC" not in result.event.remediation and "ROW_REMAPPER" not in result.event.remediation
    assert "reboot" in result.event.remediation and "recovery action" in result.event.remediation

    # a read of the card with no recovery action ends the run: the next reset-required read is a warning again
    read = {"available": True, "gpus": [{"index": 4, "uuid": "GPU-4", "recovery_action": 0}]}
    assert (await check.run(ctx(_report("ok", flags=[], nvml=read)))).event.reason_code == Msg.OK.reason
    assert (await check.run(ctx())).event.reason_code == Msg.RESET_ADVISED.reason
    # a pending remap alone is never escalated
    remap = _report("ok", flags=[], warnings=["gpu 1 (GPU-1): row remap pending"])
    for _ in range(limit + 1):
        assert (await check.run(ctx(remap))).event.reason_code == Msg.RESET_ADVISED.reason


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action, flags",
    [
        ("GPU_RESET", []),
        ("BUS_RESET", []),
        ("BUS_RESET", ["gpu 4 (GPU-4): row remap failed"]),
    ],
)
async def test_under_a_live_rental_a_reset_required_card_beside_a_working_one_sends_no_reset(
    context_factory, action, flags
):
    from neurons.validators.src.services.task.checks import gpu_memory_health

    gpu_memory_health._reset_required_streak.clear()
    gpu_memory_health._card_recovery_runs.clear()
    gpus = [HEALTHY, {"index": 4, "uuid": "GPU-4", "recovery_action": 1}]
    stdout = _report(
        "flagged" if flags else "ok", flags=flags, nvml={"available": True, "gpus": gpus},
        warnings=[f"gpu 4 (GPU-4): NVML recovery action {action} required"],
    )
    check = GpuMemoryHealthCheck()
    for _ in range(gpu_memory_health.RESET_REQUIRED_STREAK_LIMIT - 1):
        await check.run(make_ctx(context_factory, FakeRunner(stdout), rented_data=_live_rental()))
    result = await check.run(make_ctx(context_factory, FakeRunner(stdout), rented_data=_live_rental()))

    assert (result.passed, result.fatal) == (False, False)
    assert result.updates == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("held, reset", [(["GPU-4"], True), (["GPU-0", "GPU-4"], False), (None, False)])
async def test_a_free_working_card_does_not_withhold_the_reset_of_a_rental_whose_cards_all_failed(
    context_factory, held, reset
):
    nvml = {"available": True, "gpus": [{"index": 0, "uuid": "GPU-0"}, {"index": 4, "uuid": "GPU-4"}]}
    runner = FakeRunner(_report("flagged", flags=["gpu 4 (GPU-4): row remap failed"], nvml=nvml))

    result = await GpuMemoryHealthCheck().run(make_ctx(context_factory, runner, rented_data=_live_rental(held)))

    assert result.updates == (RENTED_RESET if reset else {})


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_reads, reset", [(0, True), (1, False)])
async def test_a_card_with_a_full_reset_run_counts_as_broken_while_its_action_is_unread(
    context_factory, missing_reads, reset
):
    from neurons.validators.src.services.task.checks import gpu_memory_health

    gpu_memory_health._reset_required_streak.clear()
    gpu_memory_health._card_recovery_runs.clear()
    check = GpuMemoryHealthCheck()

    def ctx(out):
        return make_ctx(context_factory, FakeRunner(out), rented_data=_live_rental(["GPU-2", "GPU-4"]))

    for _ in range(gpu_memory_health.RESET_REQUIRED_STREAK_LIMIT - missing_reads):
        await check.run(ctx(_report("ok", flags=[], warnings=RESET_REQUIRED)))
    nvml = {"available": True, "gpus": [BROKEN, {"index": 4, "uuid": "GPU-4", "recovery_action": None}]}
    result = await check.run(ctx(_report("flagged", flags=FLAGS, nvml=nvml)))
    unflagged = await check.run(ctx(_report("ok", flags=[], nvml=nvml)))

    assert result.updates == (RENTED_RESET if reset else {})
    assert unflagged.updates == ({} if reset else {"idle_check_passed": True})


@pytest.mark.asyncio
async def test_a_reset_run_of_a_card_no_longer_listed_ends(context_factory):
    # review on lio#2548: after the GPU set is re-anchored the old card is gone, so its run must not stand forever
    from neurons.validators.src.services.task.checks import gpu_memory_health

    gpu_memory_health._reset_required_streak.clear()
    check = GpuMemoryHealthCheck()

    def ctx(out):
        return make_ctx(context_factory, FakeRunner(out), rented_data=_live_rental())

    for _ in range(2):
        await check.run(ctx(_report("ok", flags=[], warnings=RESET_REQUIRED)))
    key = (ctx("").miner_hotkey, ctx("").executor.uuid)
    assert gpu_memory_health._reset_required_streak[key] == {"GPU-4": 2}

    unread = {"available": True, "gpus": [{"index": 4, "uuid": "GPU-4", "recovery_action": None}]}
    await check.run(ctx(_report("ok", flags=[], nvml=unread)))
    assert gpu_memory_health._reset_required_streak[key] == {"GPU-4": 2}

    swapped = {"available": True, "gpus": [{"index": 0, "uuid": "GPU-new", "recovery_action": None}]}
    await check.run(ctx(_report("ok", flags=[], nvml=swapped)))
    assert key not in gpu_memory_health._reset_required_streak


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "start, replays, streak_after, outcome",
    [
        # the check is not replayed: a cycle whose session drops counts once
        (0, False, 1, Msg.RESET_ADVISED.reason),
        (1, False, 2, Msg.RESET_ADVISED.reason),
        # the fault it read stands as the run's verdict on the dead session
        (2, False, 3, Msg.FAILED.reason),
        # were it replayed, the one cycle would count twice and fail the node a cycle early
        (0, True, 2, Msg.RESET_ADVISED.reason),
        (1, True, 3, Msg.FAILED.reason),
        # a fault the first run read is never replayed, so even a replayable check counts it once
        (2, True, 3, Msg.FAILED.reason),
    ],
)
async def test_a_dropped_session_counts_a_reset_required_cycle_once(
    context_factory, monkeypatch, start, replays, streak_after, outcome
):
    import asyncssh
    from neurons.validators.src.services.task import pipeline
    from neurons.validators.src.services.task.checks import gpu_memory_health

    runner = FakeRunner(_report("ok", flags=[], warnings=RESET_REQUIRED))
    dropped = MagicMock(spec=asyncssh.SSHClientConnection)
    dropped.is_closed.return_value = True
    ctx = make_ctx(context_factory, runner, rented_data=_live_rental())
    ctx = ctx.model_copy(update={"ssh": dropped})
    key = (ctx.miner_hotkey, ctx.executor.uuid)
    gpu_memory_health._reset_required_streak.clear()
    if start:
        gpu_memory_health._reset_required_streak[key] = {"GPU-4": start}
    monkeypatch.setattr(GpuMemoryHealthCheck, "replays_after_session_drop", replays)
    monkeypatch.setattr(pipeline, "SSHCommandRunner", lambda *a, **k: runner)

    async def reconnect():
        fresh = MagicMock(spec=asyncssh.SSHClientConnection)
        fresh.is_closed.return_value = False
        return fresh

    class _Sink:
        async def emit(self, event):
            pass

    run = Pipeline([GpuMemoryHealthCheck()], _Sink(), reconnect=reconnect).run(ctx)
    _, events, _ = await run
    assert events[-1].reason_code == outcome
    assert gpu_memory_health._reset_required_streak[key] == {"GPU-4": streak_after}


@pytest.mark.asyncio
async def test_a_fault_read_before_the_session_drops_in_its_marker_write_is_kept(context_factory, monkeypatch):
    # review r4481978351: the flagged reading finished, the session died while the recheck marker was saved
    import asyncssh
    from neurons.validators.src.services.task.checks import gpu_memory_health

    session = MagicMock(spec=asyncssh.SSHClientConnection)
    session.is_closed.return_value = False
    ctx = make_ctx(context_factory, FakeRunner(_report("flagged", flags=FLAGS)), rented_data=_live_rental())
    ctx = ctx.model_copy(update={"ssh": session})

    async def drops_while_saving(*args, **kwargs):
        session.is_closed.return_value = True

    monkeypatch.setattr(gpu_memory_health, "record_marker", drops_while_saving)

    class _Sink:
        async def emit(self, event):
            pass

    reconnect = AsyncMock()
    ok, events, last = await Pipeline([GpuMemoryHealthCheck()], _Sink(), reconnect=reconnect).run(ctx)

    assert not ok and not reconnect.called
    # the fault stays the last event: the availability entry and the rollout window both read that one
    assert [e.reason_code for e in events] == [Msg.FAILED.reason]
    # the finding and its verification reset are published, not dropped with the run
    [entry] = availability_errors(events)
    assert entry.reason_code == AvailabilityErrorCode.GPU_MEMORY_HEALTH_FAILED
    assert last.clear_verified_job_info is True
    assert last.clear_verified_job_evidence["rented_pod_ids"] == ["pod-1"]
