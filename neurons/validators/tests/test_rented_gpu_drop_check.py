"""RENTED_GPU_DROP: a rented node that lost a GPU is reported the cycle it is seen, once per incident."""

import asyncio
import dataclasses
import json
from unittest.mock import patch

import pytest
from neurons.validators.src.services.task.checks import (
    GpuMemoryHealthCheck,
    MachineSpecScrapeCheck,
    RentedGpuDropCheck,
    machine_spec_scrape,
    rented_gpu_drop,
)
from neurons.validators.src.services.task.checks.rented_gpu_drop import (
    FAULT_ANCHORED_MISSING,
    FAULT_BELOW_RENTED,
    FAULT_DETAILS_SHORT,
    FAULT_ECC_UNCORRECTED,
    FAULT_GPU_RESET_REQUIRED,
    FAULT_NVML_ERROR,
    judge_rented_gpus,
)
from neurons.validators.src.services.task.messages import RentedGpuDropMessages as Msg
from neurons.validators.src.services.task.pipeline_factory import PipelineFactory
from protocol.vc_protocol.compute_requests import (
    RentedExecutor,
    RentedExecutorsResponse,
    RentedGpuDropResponse,
    RentedPod,
)

from services.executor_api_client import LiumdAnswer
from tests.helpers import (
    FakeRedis,
    build_context_config,
    build_services,
    build_state,
    default_executor,
)
from tests.test_gpu_fault_probe_check import FakeRunner
from tests.test_gpu_memory_health_check import _report
from tests.test_machine_spec_scrape_check import DummySSHCommandRunner, make_command_result

MODEL = "NVIDIA GeForce RTX 5090"
UUIDS = [f"GPU-a0a{i}-0000-0000-0000-00000000000{i}" for i in range(8)]
POD_ID = "00000000-0000-4000-8000-000000000001"
NOTIFIED = RentedGpuDropResponse(recorded=True, delivery="notified")


@pytest.fixture(autouse=True)
def _clear_local_marks():
    rented_gpu_drop._LOCAL_MARKS.clear()
    yield
    rented_gpu_drop._LOCAL_MARKS.clear()


def _details(uuids: list[str]) -> list[dict]:
    return [{"name": MODEL, "uuid": uuid, "capacity": 32607} for uuid in uuids]


def _rented(
    executor_uuid: str,
    *,
    status: str | None = "RUNNING",
    gpu_count: int | None = 8,
    pods: list[RentedPod] | None = None,
    owner: str = "miner-hotkey",
) -> RentedExecutorsResponse:
    return RentedExecutorsResponse(
        executors={
            executor_uuid: RentedExecutor(
                miner_hotkey=owner,
                executor_ip_address="127.0.0.1",
                executor_ip_port="8001",
                pods=pods
                or [
                    RentedPod(
                        pod_id=POD_ID,
                        container_name="container_pod1",
                        gpu_count=gpu_count,
                        status=status,
                    )
                ],
            )
        }
    )


def _ctx(
    context_factory,
    services,
    *,
    listed: list[str],
    count: int = 8,
    scrape_error: str | None = None,
    rented=True,
    anchor: list[str] = UUIDS,
    host: dict | None = None,
    **rented_kwargs,
):
    executor = default_executor()
    specs: dict = {"gpu": {"count": count, "details": _details(listed)}, **(host or {})}
    if scrape_error is not None:
        specs["gpu_scrape_error"] = scrape_error
    state = build_state(
        specs=specs,
        gpu_count=count,
        gpu_details=_details(listed),
        gpu_uuids=",".join(listed),
        rented_data=_rented(executor.uuid, **rented_kwargs)
        if rented
        else RentedExecutorsResponse(executors={}),
    )
    return context_factory(
        services=services,
        state=state,
        executor=executor,
        verified={"spec": f"{MODEL}:8", "uuids": ",".join(anchor)},
        ssh=_attest_ssh([{"uuid": u, "cert_rc": 3} for u in listed]),
    )


def _services(answer=NOTIFIED, redis=None):
    services = build_services(redis=redis or FakeRedis())
    services.backend.report_rented_gpu_drop.return_value = answer
    return services


def _states(services) -> list[str]:
    return [
        call.kwargs["state"] for call in services.backend.report_rented_gpu_drop.await_args_list
    ]


# --- the pure rule ------------------------------------------------------------------------------------------------


BR, DS, AM, NV = FAULT_BELOW_RENTED, FAULT_DETAILS_SHORT, FAULT_ANCHORED_MISSING, FAULT_NVML_ERROR


# --- the check ----------------------------------------------------------------------------------------------------




def _start_liumd_with_specs(specs: dict):
    answer = LiumdAnswer(
        nonce="nonce",
        executor_uuid="executor-123",
        executor_version="liumd/0.1.0",
        elapsed_ms=1,
        deadline_hit=False,
        steps={},
        round_trip_ms=2,
        specs=specs,
    )

    async def done():
        return answer

    task = asyncio.ensure_future(done())
    return lambda _ctx: task

async def _scrape_listing_no_gpu(
    context_factory, services, *, count, scrape_error, anchor=UUIDS, **rented_kwargs
):
    data: dict = {"data_gpu": {"gpu_count": count, "gpu_details": []}}
    if scrape_error:
        data["gpu_scrape_error"] = scrape_error
    executor = default_executor()
    ctx = context_factory(
        services=services,
        config=build_context_config(
            machine_scrape_filename="scrape.sh", machine_scrape_timeout=300, obfuscation_keys={}
        ),
        state=build_state(
            remote_dir="/remote/path", rented_data=_rented(executor.uuid, **rented_kwargs)
        ),
        runner=DummySSHCommandRunner(
            result=make_command_result(success=False, exit_code=1, stdout="")
        ),
        executor=executor,
        verified={"uuids": ",".join(anchor)},
        encrypt_key="test-encrypt-key",
    )
    specs = {"gpu": {"count": count, "details": []}, "gpu_processes": []}
    if scrape_error:
        specs["gpu_scrape_error"] = scrape_error
    with patch(
        "neurons.validators.src.services.task.liumd_facts.start_liumd_facts",
        _start_liumd_with_specs(specs),
    ):
        return await MachineSpecScrapeCheck().run(ctx)


@pytest.mark.asyncio
async def test_a_scrape_that_lists_no_gpu_on_an_idle_node_posts_nothing(context_factory):
    services = _services()

    result = await _scrape_listing_no_gpu(
        context_factory, services, count=8, scrape_error="NVMLError(999)", status="STOPPED"
    )

    assert result.passed is False
    services.backend.report_rented_gpu_drop.assert_not_awaited()
    # only the GPU loss hold (DAH-4457) is written; no rented-GPU-drop mark
    assert [key.split(":")[0] for key in services.redis.store] == ["gpu_loss_hold"]


async def _run_with_memory_read(context_factory, services, stdout: str):
    ctx = _ctx(context_factory, services, listed=UUIDS).model_copy(
        update={"runner": FakeRunner(stdout)}
    )
    return await RentedGpuDropCheck().run(ctx), ctx


@pytest.mark.asyncio
async def test_a_listed_card_with_uncorrected_ecc_is_reported_as_lost(context_factory):
    services = _services()
    flags = [f"gpu 3 ({UUIDS[3]}): 1 uncorrected ECC error(s) since the driver loaded"]

    result, ctx = await _run_with_memory_read(
        context_factory, services, _report("flagged", flags=flags)
    )

    assert result.event.reason_code == Msg.DROP.reason
    assert result.event.what_we_saw["faults"] == [FAULT_ECC_UNCORRECTED]
    call = services.backend.report_rented_gpu_drop.await_args
    assert call.kwargs["faults"] == [FAULT_ECC_UNCORRECTED]
    assert call.kwargs["missing_uuids"] == [UUIDS[3]]
    assert call.kwargs["expected_gpu_count"] == call.kwargs["visible_gpu_count"] == 8
    # GpuMemoryHealthCheck reuses this read instead of a second SSH run
    assert result.updates["state"].memory_health.report["flags"] == flags
    assert len(ctx.runner.calls) == 1


@pytest.mark.asyncio
async def test_a_failed_memory_read_does_not_recover_an_uncorrected_ecc_incident(context_factory):
    services = _services()
    flags = [f"gpu 3 ({UUIDS[3]}): 1 uncorrected ECC error(s) since the driver loaded"]
    await _run_with_memory_read(context_factory, services, _report("flagged", flags=flags))

    unread, _ = await _run_with_memory_read(
        context_factory, services, _report("error", flags=[], nvml={"available": False})
    )
    assert unread.event.reason_code == Msg.OK.reason
    assert _states(services) == ["fault"]

    healthy = {"available": True, "gpus": [{"index": 3, "uuid": UUIDS[3], "ecc_uncorrected": 0}]}
    healed, _ = await _run_with_memory_read(
        context_factory, services, _report("ok", flags=[], nvml=healthy)
    )
    assert healed.event.reason_code == Msg.RECOVERED.reason
    assert _states(services) == ["fault", "recovered"]


ECC_FLAGS = [f"gpu 3 ({UUIDS[3]}): 1 uncorrected ECC error(s) since the driver loaded"]
RESET_WARNINGS = [f"gpu 3 ({UUIDS[3]}): NVML recovery action GPU_RESET required"]
NVML_CLEAN = {"available": True, "gpus": [{"index": 3, "uuid": UUIDS[3], "ecc_uncorrected": 0}]}


@pytest.fixture(autouse=True)
def _no_reset_runs_between_tests():
    # the runs live in process memory: one test's run must not count toward the next test's
    from neurons.validators.src.services.task.checks import gpu_memory_health

    gpu_memory_health._reset_required_streak.clear()
    gpu_memory_health._card_recovery_runs.clear()
    yield
    gpu_memory_health._reset_required_streak.clear()
    gpu_memory_health._card_recovery_runs.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize("counted_before, reported", [(0, False), (1, False), (2, True)])
async def test_a_card_nvml_keeps_asking_to_reset_is_lost_once_the_memory_check_would_fail_it(
    context_factory, counted_before, reported
):
    """DAH-7421 (F-2007): no uncorrected ECC and no new Xid, but a recovery action still required on the read where
    GpuMemoryHealthCheck's streak reaches RESET_REQUIRED_STREAK_LIMIT: the same verdict here, on that cycle."""
    from neurons.validators.src.services.task.checks import gpu_memory_health

    services = _services()
    ctx = _ctx(context_factory, services, listed=UUIDS).model_copy(
        update={"runner": FakeRunner(_report("ok", flags=[], warnings=RESET_WARNINGS, nvml=NVML_CLEAN))}
    )
    gpu_memory_health._reset_required_streak.clear()
    if counted_before:
        gpu_memory_health._reset_required_streak[(ctx.miner_hotkey, ctx.executor.uuid)] = {UUIDS[3]: counted_before}
        gpu_memory_health._card_recovery_runs[(ctx.miner_hotkey, ctx.executor.uuid)] = {UUIDS[3]: counted_before}

    result = await RentedGpuDropCheck().run(ctx)
    failed = await GpuMemoryHealthCheck().run(ctx.model_copy(update=result.updates))

    assert (result.event.reason_code == Msg.DROP.reason) is reported
    assert failed.passed is not reported
    if reported:
        call = services.backend.report_rented_gpu_drop.await_args
        # its own fault name: the notice says the card needs a reset, never uncorrected ECC
        assert (call.kwargs["faults"], call.kwargs["missing_uuids"]) == ([FAULT_GPU_RESET_REQUIRED], [UUIDS[3]])
    else:
        services.backend.report_rented_gpu_drop.assert_not_awaited()
    gpu_memory_health._reset_required_streak.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize("action, reported", [("NODE_REBOOT", True), ("DRAIN_AND_RESET", True), ("DRAIN_P2P", False), (5, False)])
async def test_only_a_reset_or_reboot_recovery_action_is_reported_on_a_rented_card(context_factory, action, reported):
    # DAH-7421 review point 4: DRAIN_P2P is the GPU processes' own drain, and an undocumented code is no reset request
    from neurons.validators.src.services.task.checks import gpu_memory_health

    services = _services()
    ctx = _ctx(context_factory, services, listed=UUIDS).model_copy(
        update={
            "runner": FakeRunner(
                _report("ok", flags=[], warnings=[f"gpu 3 ({UUIDS[3]}): NVML recovery action {action} required"], nvml=NVML_CLEAN)
            )
        }
    )
    gpu_memory_health._reset_required_streak.clear()
    gpu_memory_health._reset_required_streak[(ctx.miner_hotkey, ctx.executor.uuid)] = {UUIDS[3]: 2}
    gpu_memory_health._card_recovery_runs[(ctx.miner_hotkey, ctx.executor.uuid)] = {UUIDS[3]: 2}

    result = await RentedGpuDropCheck().run(ctx)

    assert (result.event.reason_code == Msg.DROP.reason) is reported
    assert services.backend.report_rented_gpu_drop.await_count == int(reported)
    gpu_memory_health._reset_required_streak.clear()


@pytest.mark.asyncio
async def test_a_card_mixing_a_reset_with_another_recovery_action_is_reported_only_after_three_reset_reads_in_a_row(
    context_factory,
):
    # lio#2548 review: the reported run counts only the reads that ask for a reset or reboot; a read naming the card
    # with another action starts it over
    from neurons.validators.src.services.task.checks import gpu_memory_health

    services = _services()
    gpu_memory_health._reset_required_streak.clear()
    drain = [f"gpu 3 ({UUIDS[3]}): NVML recovery action DRAIN_P2P required"]
    reads = [RESET_WARNINGS, drain, RESET_WARNINGS, RESET_WARNINGS, RESET_WARNINGS]
    reported = []
    for warnings in reads:
        result = await _memory_cycle(context_factory, services, _report("ok", flags=[], warnings=warnings, nvml=NVML_CLEAN))
        reported.append(result.event.reason_code == Msg.DROP.reason)

    assert reported == [False, False, False, False, True]
    gpu_memory_health._reset_required_streak.clear()


@pytest.mark.asyncio
async def test_the_reset_streak_is_counted_per_card(context_factory):
    # review on lio#2548: cards taking turns to ask for a reset never build one streak, so neither is failed
    from neurons.validators.src.services.task.checks import gpu_memory_health

    other = [f"gpu 5 ({UUIDS[5]}): NVML recovery action GPU_RESET required"]
    services = _services()
    gpu_memory_health._reset_required_streak.clear()
    for warnings in (RESET_WARNINGS, other, RESET_WARNINGS, other):
        ctx = _ctx(context_factory, services, listed=UUIDS).model_copy(
            update={"runner": FakeRunner(_report("ok", flags=[], warnings=warnings, nvml=NVML_CLEAN))}
        )
        result = await RentedGpuDropCheck().run(ctx)
        memory = await GpuMemoryHealthCheck().run(ctx.model_copy(update=result.updates))
        assert (result.event.reason_code, memory.passed) == (Msg.OK.reason, True)
    services.backend.report_rented_gpu_drop.assert_not_awaited()
    gpu_memory_health._reset_required_streak.clear()


@pytest.mark.asyncio
async def test_a_reset_required_card_stays_reported_when_another_card_is_flagged(context_factory):
    # review on lio#2548 at e34f081: a flagged read still carries the warnings of the other cards
    from neurons.validators.src.services.task.checks import gpu_memory_health

    services = _services()
    gpu_memory_health._reset_required_streak.clear()
    flagged = [f"gpu 5 ({UUIDS[5]}): 1 uncorrected ECC error(s) since the driver loaded"]
    for report in [_report("ok", flags=[], warnings=RESET_WARNINGS, nvml=NVML_CLEAN)] * 3 + [
        _report("flagged", flags=flagged, warnings=RESET_WARNINGS, nvml=NVML_CLEAN)
    ]:
        ctx = _ctx(context_factory, services, listed=UUIDS).model_copy(update={"runner": FakeRunner(report)})
        result = await RentedGpuDropCheck().run(ctx)
        await GpuMemoryHealthCheck().run(ctx.model_copy(update=result.updates))

    call = services.backend.report_rented_gpu_drop.await_args
    assert call.kwargs["missing_uuids"] == [UUIDS[3], UUIDS[5]]
    assert call.kwargs["faults"] == [FAULT_ECC_UNCORRECTED, FAULT_GPU_RESET_REQUIRED]
    assert gpu_memory_health._reset_required_streak[(ctx.miner_hotkey, ctx.executor.uuid)] == {UUIDS[3]: 4}
    gpu_memory_health._reset_required_streak.clear()


@pytest.mark.asyncio
async def test_a_reset_incident_on_a_card_whose_ecc_nvml_cannot_read_recovers_after_the_reset(context_factory):
    # review on lio#2548 at 936f1d9: the reset incident held on ecc_unread (via mark.ecc) until the rental ended
    from neurons.validators.src.services.task.checks import gpu_memory_health

    services = _services()
    gpu_memory_health._reset_required_streak.clear()
    no_ecc = {"available": True, "gpus": [{"index": 3, "uuid": UUIDS[3], "ecc_uncorrected": None}]}

    async def cycle(report):
        ctx = _ctx(context_factory, services, listed=UUIDS).model_copy(update={"runner": FakeRunner(report)})
        result = await RentedGpuDropCheck().run(ctx)
        await GpuMemoryHealthCheck().run(ctx.model_copy(update=result.updates))
        return result

    for _ in range(3):
        await cycle(_report("ok", flags=[], warnings=RESET_WARNINGS, nvml=no_ecc))
    assert _states(services) == ["fault"]
    assert services.backend.report_rented_gpu_drop.await_args.kwargs["faults"] == [FAULT_GPU_RESET_REQUIRED]

    reset = {"available": True, "gpus": [{**no_ecc["gpus"][0], "recovery_action": 0}]}
    healed = await cycle(_report("ok", flags=[], nvml=reset))
    assert healed.event.reason_code == Msg.RECOVERED.reason
    assert _states(services) == ["fault", "recovered"]
    gpu_memory_health._reset_required_streak.clear()


@pytest.mark.asyncio
async def test_a_failed_memory_read_keeps_a_reset_incident_open(context_factory):
    # an unread memory read is no proof the card asked to reset healed
    from neurons.validators.src.services.task.checks import gpu_memory_health

    services = _services()
    gpu_memory_health._reset_required_streak.clear()
    for _ in range(3):
        ctx = _ctx(context_factory, services, listed=UUIDS).model_copy(
            update={"runner": FakeRunner(_report("ok", flags=[], warnings=RESET_WARNINGS, nvml=NVML_CLEAN))}
        )
        result = await RentedGpuDropCheck().run(ctx)
        await GpuMemoryHealthCheck().run(ctx.model_copy(update=result.updates))
    assert _states(services) == ["fault"]

    failed, _ = await _run_with_memory_read(
        context_factory, services, _report("error", flags=[], nvml={"available": False})
    )
    # the card is still named; the same evidence is not posted twice
    assert failed.event.reason_code == Msg.DROP.reason
    assert _states(services) == ["fault"]
    gpu_memory_health._reset_required_streak.clear()


@pytest.mark.asyncio
async def test_an_unread_recovery_action_neither_recovers_nor_ends_the_reset_run(context_factory):
    # review on lio#2548: NVML could not read the card's recovery action, so the read proves nothing either way
    from neurons.validators.src.services.task.checks import gpu_memory_health

    services = _services()
    gpu_memory_health._reset_required_streak.clear()

    async def cycle(report):
        ctx = _ctx(context_factory, services, listed=UUIDS).model_copy(update={"runner": FakeRunner(report)})
        result = await RentedGpuDropCheck().run(ctx)
        await GpuMemoryHealthCheck().run(ctx.model_copy(update=result.updates))
        return result

    for _ in range(3):
        await cycle(_report("ok", flags=[], warnings=RESET_WARNINGS, nvml=NVML_CLEAN))
    assert _states(services) == ["fault"]
    probe = _ctx(context_factory, services, listed=UUIDS)
    key = (probe.miner_hotkey, probe.executor.uuid)

    unread = await cycle(_report("ok", flags=[], nvml=NVML_CLEAN))
    assert unread.event.reason_code == Msg.DROP.reason
    assert _states(services) == ["fault"]
    assert gpu_memory_health._reset_required_streak[key] == {UUIDS[3]: 3}

    read = {"available": True, "gpus": [{**NVML_CLEAN["gpus"][0], "recovery_action": 0}]}
    healed = await cycle(_report("ok", flags=[], nvml=read))
    assert healed.event.reason_code == Msg.RECOVERED.reason
    assert _states(services) == ["fault", "recovered"]
    assert key not in gpu_memory_health._reset_required_streak
    gpu_memory_health._reset_required_streak.clear()


@pytest.mark.asyncio
async def test_a_card_still_asking_to_reset_below_the_streak_keeps_an_incident_open(context_factory):
    # a validator restart starts the streak over: the card is not healed, so no recovery is posted
    from neurons.validators.src.services.task.checks import gpu_memory_health

    services = _services()
    await _run_with_memory_read(context_factory, services, _report("flagged", flags=ECC_FLAGS))
    gpu_memory_health._reset_required_streak.clear()

    pending, _ = await _run_with_memory_read(
        context_factory, services, _report("ok", flags=[], warnings=RESET_WARNINGS, nvml=NVML_CLEAN)
    )

    assert pending.event.reason_code == Msg.OK.reason
    assert _states(services) == ["fault"]
    gpu_memory_health._reset_required_streak.clear()


async def _reset_incident(context_factory, services):
    """X (UUIDS[3]) asks to reset for RESET_REQUIRED_STREAK_LIMIT reads: the incident is posted naming it."""
    from neurons.validators.src.services.task.checks import gpu_memory_health

    gpu_memory_health._reset_required_streak.clear()
    for _ in range(3):
        await _memory_cycle(context_factory, services, _report("ok", flags=[], warnings=RESET_WARNINGS, nvml=NVML_CLEAN))
    assert _states(services) == ["fault"]


async def _memory_cycle(context_factory, services, report):
    ctx = _ctx(context_factory, services, listed=UUIDS).model_copy(update={"runner": FakeRunner(report)})
    result = await RentedGpuDropCheck().run(ctx)
    await GpuMemoryHealthCheck().run(ctx.model_copy(update=result.updates))
    return result


def _restart_validator():
    # Redis (the services' FakeRedis) keeps the mark; this process's reset runs and local marks are gone
    from neurons.validators.src.services.task.checks import gpu_memory_health

    gpu_memory_health._reset_required_streak.clear()
    gpu_memory_health._card_recovery_runs.clear()
    rented_gpu_drop._LOCAL_MARKS.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [False, True])
async def test_a_reset_card_stays_named_when_another_card_is_flagged_later(context_factory, restart):
    # DAH-7421 review case 1: X has a reset incident, Y is flagged by the memory read; X's recovery action is unread,
    # or a restart put X below the streak: the report still names X
    from neurons.validators.src.services.task.checks import gpu_memory_health

    services = _services()
    await _reset_incident(context_factory, services)
    if restart:
        _restart_validator()
    flagged = [f"gpu 5 ({UUIDS[5]}): 1 uncorrected ECC error(s) since the driver loaded"]
    gpus = [{"index": 3, "uuid": UUIDS[3], "ecc_uncorrected": 0}, {"index": 5, "uuid": UUIDS[5], "ecc_uncorrected": 1}]

    result = await _memory_cycle(
        context_factory,
        services,
        _report("flagged", flags=flagged, warnings=RESET_WARNINGS if restart else [], nvml={"available": True, "gpus": gpus}),
    )

    assert result.event.reason_code == Msg.DROP.reason
    call = services.backend.report_rented_gpu_drop.await_args
    assert call.kwargs["missing_uuids"] == [UUIDS[3], UUIDS[5]]
    assert call.kwargs["faults"] == [FAULT_ECC_UNCORRECTED, FAULT_GPU_RESET_REQUIRED]
    gpu_memory_health._reset_required_streak.clear()


@pytest.mark.asyncio
async def test_an_unread_recovery_action_after_a_restart_does_not_recover_a_reset_incident(context_factory):
    # DAH-7421 review case 2: the mark is in Redis, the reset run was only in process memory
    from neurons.validators.src.services.task.checks import gpu_memory_health

    services = _services()
    await _reset_incident(context_factory, services)
    _restart_validator()

    unread = await _memory_cycle(context_factory, services, _report("ok", flags=[], nvml=NVML_CLEAN))

    assert unread.event.reason_code == Msg.DROP.reason
    assert _states(services) == ["fault"]
    read = {"available": True, "gpus": [{**NVML_CLEAN["gpus"][0], "recovery_action": 0}]}
    healed = await _memory_cycle(context_factory, services, _report("ok", flags=[], nvml=read))
    assert healed.event.reason_code == Msg.RECOVERED.reason
    assert _states(services) == ["fault", "recovered"]
    gpu_memory_health._reset_required_streak.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["DRAIN_P2P", 5])
async def test_an_ecc_incident_recovers_beside_another_card_whose_recovery_action_is_no_reset(context_factory, action):
    # lio#2548 review: Y's recovery action that is never reported (no reset or reboot) does not hold X's incident open
    from neurons.validators.src.services.task.checks import gpu_memory_health

    services = _services()
    gpu_memory_health._reset_required_streak.clear()
    await _memory_cycle(context_factory, services, _report("flagged", flags=ECC_FLAGS))
    assert _states(services) == ["fault"]
    gpus = [
        {"index": 3, "uuid": UUIDS[3], "ecc_uncorrected": 0},
        {"index": 5, "uuid": UUIDS[5], "ecc_uncorrected": 0},
    ]
    other = [f"gpu 5 ({UUIDS[5]}): NVML recovery action {action} required"]

    healed = await _memory_cycle(
        context_factory, services, _report("ok", flags=[], warnings=other, nvml={"available": True, "gpus": gpus})
    )

    assert healed.event.reason_code == Msg.RECOVERED.reason
    assert _states(services) == ["fault", "recovered"]
    gpu_memory_health._reset_required_streak.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["DRAIN_P2P", 5])
async def test_an_ecc_incident_recovers_beside_an_unread_run_another_card_built_on_no_reset(context_factory, action):
    # lio#2548 review: Y's stored run came from a recovery action that is never reported, so Y's unread action on a
    # later read does not hold X's incident open either
    from neurons.validators.src.services.task.checks import gpu_memory_health

    services = _services()
    _restart_validator()
    other = [f"gpu 5 ({UUIDS[5]}): NVML recovery action {action} required"]
    sick = [{"index": 3, "uuid": UUIDS[3], "ecc_uncorrected": 1}, {"index": 5, "uuid": UUIDS[5], "ecc_uncorrected": 0}]
    await _memory_cycle(
        context_factory, services, _report("flagged", flags=ECC_FLAGS, warnings=other, nvml={"available": True, "gpus": sick})
    )
    assert _states(services) == ["fault"]
    probe = _ctx(context_factory, services, listed=UUIDS)
    assert gpu_memory_health._reset_required_streak[(probe.miner_hotkey, probe.executor.uuid)] == {UUIDS[5]: 1}
    clean = [{**gpu, "ecc_uncorrected": 0} for gpu in sick]

    healed = await _memory_cycle(context_factory, services, _report("ok", flags=[], nvml={"available": True, "gpus": clean}))

    assert healed.event.reason_code == Msg.RECOVERED.reason
    assert _states(services) == ["fault", "recovered"]
    _restart_validator()


@pytest.mark.asyncio
async def test_an_ecc_card_stays_named_beside_a_reset_card_while_its_ecc_is_unread(context_factory):
    # lio#2548 review: re-judging the incident for X's pending reset must not drop Y, whose ECC this read could not read
    services = _services()
    ecc_y = [f"gpu 5 ({UUIDS[5]}): 1 uncorrected ECC error(s) since the driver loaded"]
    both = [{"index": 3, "uuid": UUIDS[3], "ecc_uncorrected": 0}, {"index": 5, "uuid": UUIDS[5], "ecc_uncorrected": 1}]
    for _ in range(3):
        await _memory_cycle(
            context_factory,
            services,
            _report("flagged", flags=ecc_y, warnings=RESET_WARNINGS, nvml={"available": True, "gpus": both}),
        )
    assert services.backend.report_rented_gpu_drop.await_args.kwargs["missing_uuids"] == [UUIDS[3], UUIDS[5]]
    unread = [both[0], {**both[1], "ecc_uncorrected": None}]

    result = await _memory_cycle(context_factory, services, _report("ok", flags=[], nvml={"available": True, "gpus": unread}))

    assert result.event.reason_code == Msg.DROP.reason
    call = services.backend.report_rented_gpu_drop.await_args
    assert call.kwargs["missing_uuids"] == [UUIDS[3], UUIDS[5]]
    assert call.kwargs["faults"] == [FAULT_ECC_UNCORRECTED, FAULT_GPU_RESET_REQUIRED]


@pytest.mark.asyncio
async def test_an_ecc_card_read_clean_drops_out_while_another_card_still_asks_to_reset(context_factory):
    # lio#2548 review: X still asking to reset leaves the memory read inconclusive, but Y's own ECC was read clean
    services = _services()
    ecc_y = [f"gpu 5 ({UUIDS[5]}): 1 uncorrected ECC error(s) since the driver loaded"]
    both = [{"index": 3, "uuid": UUIDS[3], "ecc_uncorrected": 0}, {"index": 5, "uuid": UUIDS[5], "ecc_uncorrected": 1}]
    for _ in range(3):
        await _memory_cycle(
            context_factory,
            services,
            _report("flagged", flags=ecc_y, warnings=RESET_WARNINGS, nvml={"available": True, "gpus": both}),
        )
    assert services.backend.report_rented_gpu_drop.await_args.kwargs["missing_uuids"] == [UUIDS[3], UUIDS[5]]
    clean = [both[0], {**both[1], "ecc_uncorrected": 0}]

    result = await _memory_cycle(
        context_factory, services, _report("ok", flags=[], warnings=RESET_WARNINGS, nvml={"available": True, "gpus": clean})
    )

    assert result.event.reason_code == Msg.DROP.reason
    call = services.backend.report_rented_gpu_drop.await_args
    assert call.kwargs["missing_uuids"] == [UUIDS[3]]
    assert call.kwargs["faults"] == [FAULT_GPU_RESET_REQUIRED]
    # lio#2548 review: the mark now names no ECC card, so Y starting to ask to reset does not hold X's recovery
    cleared = [{**clean[0], "recovery_action": 0}, clean[1]]
    y_reset = [f"gpu 5 ({UUIDS[5]}): NVML recovery action GPU_RESET required"]

    healed = await _memory_cycle(
        context_factory, services, _report("ok", flags=[], warnings=y_reset, nvml={"available": True, "gpus": cleared})
    )

    assert healed.event.reason_code == Msg.RECOVERED.reason
    assert _states(services)[-1] == "recovered"


@pytest.mark.asyncio
async def test_an_ecc_card_the_gpu_set_was_re_anchored_without_drops_out_beside_a_reset_card(context_factory):
    # lio#2548 review: Y left the GPU set, so its ECC hold ends there as X's pending reset does
    services = _services()
    ecc_y = [f"gpu 5 ({UUIDS[5]}): 1 uncorrected ECC error(s) since the driver loaded"]
    both = [{"index": 3, "uuid": UUIDS[3], "ecc_uncorrected": 0}, {"index": 5, "uuid": UUIDS[5], "ecc_uncorrected": 1}]
    for _ in range(3):
        await _memory_cycle(
            context_factory,
            services,
            _report("flagged", flags=ecc_y, warnings=RESET_WARNINGS, nvml={"available": True, "gpus": both}),
        )
    assert services.backend.report_rented_gpu_drop.await_args.kwargs["missing_uuids"] == [UUIDS[3], UUIDS[5]]
    cards = [*UUIDS[:5], "GPU-b0b5-0000-0000-0000-000000000005", *UUIDS[6:]]
    report = _report("ok", flags=[], warnings=RESET_WARNINGS, nvml={"available": True, "gpus": [both[0]]})
    ctx = _ctx(context_factory, services, listed=cards, anchor=cards).model_copy(update={"runner": FakeRunner(report)})

    result = await RentedGpuDropCheck().run(ctx)

    assert result.event.reason_code == Msg.DROP.reason
    call = services.backend.report_rented_gpu_drop.await_args
    assert call.kwargs["missing_uuids"] == [UUIDS[3]]
    assert call.kwargs["faults"] == [FAULT_GPU_RESET_REQUIRED]


@pytest.mark.asyncio
async def test_an_ecc_incident_recovers_when_its_card_reads_clean_while_another_card_starts_asking_to_reset(
    context_factory,
):
    # lio#2548 review: X asking to reset, below the streak and in no incident, leaves the read inconclusive for the
    # whole node, but Y's own ECC was read clean, so Y's incident recovers
    services = _services()
    both = [{"index": 3, "uuid": UUIDS[3], "ecc_uncorrected": 0}, {"index": 5, "uuid": UUIDS[5], "ecc_uncorrected": 1}]
    ecc_y = [f"gpu 5 ({UUIDS[5]}): 1 uncorrected ECC error(s) since the driver loaded"]
    await _memory_cycle(context_factory, services, _report("flagged", flags=ecc_y, nvml={"available": True, "gpus": both}))
    assert _states(services) == ["fault"]
    clean = [both[0], {**both[1], "ecc_uncorrected": 0}]

    healed = await _memory_cycle(
        context_factory, services, _report("ok", flags=[], warnings=RESET_WARNINGS, nvml={"available": True, "gpus": clean})
    )

    assert healed.event.reason_code == Msg.RECOVERED.reason
    assert _states(services) == ["fault", "recovered"]


_TWO_CARDS = [{"index": 3, "uuid": UUIDS[3], "ecc_uncorrected": 0}, {"index": 5, "uuid": UUIDS[5], "ecc_uncorrected": 0}]
_RESTART_STEPS = (
    [_report("ok", flags=[], warnings=RESET_WARNINGS, nvml={"available": True, "gpus": _TWO_CARDS})] * 3
    + [_report("ok", flags=[], nvml={"available": True, "gpus": _TWO_CARDS})] * 2
    + [_report("error", flags=[], nvml={"available": False})]
    + [_report("ok", flags=[], nvml={"available": True, "gpus": [{**g, "recovery_action": 0} for g in _TWO_CARDS]})] * 2
)


async def _restart_path(context_factory, restart_at):
    """Each step's verdict: the event, the cards the last report named and the incident's last posted state."""
    services = _services()
    _restart_validator()
    seen = []
    for step, report in enumerate(_RESTART_STEPS):
        if step == restart_at:
            _restart_validator()
        result = await _memory_cycle(context_factory, services, report)
        call = services.backend.report_rented_gpu_drop.await_args
        seen.append((result.event.reason_code, call.kwargs["missing_uuids"] if call else None, _states(services)[-1:]))
    _restart_validator()
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize("restart_at", range(1, len(_RESTART_STEPS)))
async def test_a_restart_at_any_step_gives_the_verdicts_of_a_validator_that_kept_running(context_factory, restart_at):
    # the restart scenario of the evidence report: X asks to reset beside a healthy Y, then unread, failed and clean
    # reads; Redis is kept, process memory is not, and both paths must name the same cards and leave the incident in
    # the same state at every step
    kept = await _restart_path(context_factory, None)
    restarted = await _restart_path(context_factory, restart_at)

    assert restarted == kept


@pytest.mark.asyncio
async def test_a_memory_read_listing_no_card_does_not_recover_a_reset_incident(context_factory):
    # DAH-7421 review case 3: a successful read with an empty card list read no recovery action
    from neurons.validators.src.services.task.checks import gpu_memory_health

    services = _services()
    await _reset_incident(context_factory, services)

    empty = await _memory_cycle(context_factory, services, _report("ok", flags=[], nvml={"available": True, "gpus": []}))

    assert empty.event.reason_code == Msg.DROP.reason
    assert _states(services) == ["fault"]
    gpu_memory_health._reset_required_streak.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize("read", ["failed", "empty"])
@pytest.mark.parametrize("reanchored", [False, True])
async def test_a_reset_card_is_dropped_only_when_the_gpu_set_is_re_anchored_without_it(context_factory, read, reanchored):
    # DAH-7421 review: an empty or failed read keeps the stored card; a GPU set re-anchored without it drops it
    from neurons.validators.src.services.task.checks import gpu_memory_health

    services = _services()
    await _reset_incident(context_factory, services)
    _restart_validator()
    cards = [*UUIDS[:3], "GPU-b0b3-0000-0000-0000-000000000003", *UUIDS[4:]] if reanchored else UUIDS
    report = _report("error") if read == "failed" else _report("ok", flags=[], nvml={"available": True, "gpus": []})
    ctx = _ctx(context_factory, services, listed=cards, anchor=cards).model_copy(update={"runner": FakeRunner(report)})

    result = await RentedGpuDropCheck().run(ctx)

    mark = rented_gpu_drop.DropMark.load(await services.redis.get(rented_gpu_drop._key(POD_ID)))
    if reanchored:
        assert result.event.reason_code == Msg.RECOVERED.reason
        assert _states(services) == ["fault", "recovered"]
        assert mark is None
    else:
        assert result.event.reason_code == Msg.DROP.reason
        assert _states(services) == ["fault"]
        assert mark.reset_uuids == [UUIDS[3]]
    gpu_memory_health._reset_required_streak.clear()


@pytest.mark.asyncio
async def test_an_owed_recovery_keeps_the_reset_card_its_read_cleared_off_the_mark(context_factory):
    # DAH-7421 review: the read clearing X leaves the recovery owed; the saved mark must not name X, or the next
    # unread cycle reports X again instead of retrying the recovery
    from neurons.validators.src.services.task.checks import gpu_memory_health

    services = _services()
    await _reset_incident(context_factory, services)
    services.backend.report_rented_gpu_drop.return_value = None
    read = {"available": True, "gpus": [{**NVML_CLEAN["gpus"][0], "recovery_action": 0}]}

    owed = await _memory_cycle(context_factory, services, _report("ok", flags=[], nvml=read))

    assert owed.event.reason_code == Msg.RECOVERED.reason
    mark = rented_gpu_drop.DropMark.load(await services.redis.get(rented_gpu_drop._key(POD_ID)))
    assert mark.recovering and mark.reset_uuids == []
    _restart_validator()
    services.backend.report_rented_gpu_drop.return_value = NOTIFIED
    retried = await _memory_cycle(context_factory, services, _report("ok", flags=[], nvml=NVML_CLEAN))
    assert retried.event.reason_code == Msg.RECOVERED.reason
    assert _states(services) == ["fault", "recovered", "recovered"]
    gpu_memory_health._reset_required_streak.clear()


@pytest.mark.asyncio
async def test_a_broken_card_on_a_partly_rented_node_is_named(context_factory):
    # counts intact: a report naming no card is refused by the backend, which maps the UUID to its renter
    services = _services()
    ctx = _ctx(context_factory, services, listed=UUIDS, gpu_count=1).model_copy(
        update={"runner": FakeRunner(_report("flagged", flags=ECC_FLAGS))}
    )

    result = await RentedGpuDropCheck().run(ctx)

    assert result.event.what_we_saw["faults"] == [FAULT_ECC_UNCORRECTED]
    call = services.backend.report_rented_gpu_drop.await_args
    assert call.kwargs["faults"] == [FAULT_ECC_UNCORRECTED]
    assert call.kwargs["missing_uuids"] == [UUIDS[3]]
    assert call.kwargs["expected_gpu_count"] == call.kwargs["visible_gpu_count"] == 8


def test_a_card_off_the_bus_and_a_broken_card_are_both_named_on_a_part_rental():
    # 8 anchored cards, one fell off the bus so NVML and the scrape list 7, and the rental holds 7
    drop = judge_rented_gpus(
        rented_gpu_count=7,
        anchor_uuids=UUIDS,
        nvml_count=7,
        listed_uuids=UUIDS[:7],
        listed_count=7,
        scrape_error=None,
        broken_uuids=[UUIDS[3]],
    )

    assert drop.missing_uuids == [UUIDS[7], UUIDS[3]]


UNREAD_MEMORY = [
    pytest.param(
        _report("flagged", flags=["gpu 3: no uuid in this flag"]), id="flag-names-no-card"
    ),
    pytest.param(
        _report(
            "ok",
            flags=[],
            nvml={
                "available": True,
                "gpus": [{"index": 3, "uuid": UUIDS[3], "ecc_uncorrected": None}],
            },
        ),
        id="ecc-read-failed-on-a-card",
    ),
    pytest.param(
        _report("ok", flags=[], nvml={"available": True, "gpus": []}), id="nvml-lists-no-card"
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("unread_stdout", UNREAD_MEMORY)
async def test_a_memory_read_that_proves_nothing_keeps_an_ecc_incident_open(
    context_factory, unread_stdout
):
    redis = FakeRedis()
    services = _services(redis=redis)
    key = f"rented_gpu_drop:{POD_ID}"
    await _run_with_memory_read(context_factory, services, _report("flagged", flags=ECC_FLAGS))
    redis.ttl.pop(key)

    unread, _ = await _run_with_memory_read(context_factory, services, unread_stdout)

    assert unread.event.reason_code == Msg.OK.reason
    assert _states(services) == ["fault"]
    # the held mark is written again, so its TTL does not run out while NVML stays unread
    assert redis.ttl[key] == rented_gpu_drop.settings.RENTED_GPU_DROP_STATE_TTL_SECONDS


@pytest.mark.asyncio
async def test_a_healthy_memory_read_reports_nothing(context_factory):
    services = _services()

    result, _ = await _run_with_memory_read(context_factory, services, _report("ok"))

    assert result.event.reason_code == Msg.OK.reason
    services.backend.report_rented_gpu_drop.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_pipeline_check_with_default_settings_reports_the_drop(context_factory):
    defaults = type(rented_gpu_drop.settings)(_env_file=None)
    check = next(c for c in PipelineFactory.build_checks() if isinstance(c, RentedGpuDropCheck))
    services = _services()

    with patch.object(rented_gpu_drop, "settings", defaults):
        result = await check.run(_ctx(context_factory, services, listed=UUIDS[:5]))

    assert result.passed and result.event.reason_code == Msg.DROP.reason
    services.backend.report_rented_gpu_drop.assert_awaited_once()


# --- an incident replayed ----------------------------------------------------------------------------------------------


# --- a whole set of other cards: the post carries them, so the backend can move the pod at once -----------------------


@pytest.mark.asyncio
async def test_a_loss_without_replacements_skips_identity_judgement(context_factory):
    services = _services()
    ctx = _ctx(context_factory, services, listed=UUIDS[:-1])

    with patch.object(rented_gpu_drop, "new_cards_withheld", return_value=None) as judge:
        await RentedGpuDropCheck().run(ctx)

    judge.assert_not_awaited()
    assert services.backend.report_rented_gpu_drop.await_args.kwargs["missing_uuids"] == UUIDS[-1:]


@pytest.mark.asyncio
async def test_a_changed_holder_before_the_drop_post_withholds_the_new_cards(context_factory):
    from tests.test_verified_job_anchor_record import _redis_service

    redis = _redis_service()
    services = _services(redis=redis)
    ctx = _ctx(context_factory, services, listed=NEW_SET).model_copy(update={"runner": FakeRunner(_report("ok"))})

    async def devices(ctx, pods):
        await redis.set_verified_job_info("miner-hotkey", "executor-999", uuids=NEW_SET[0], holders_seen={})

    with patch.object(rented_gpu_drop, "read_pod_gpu_devices", devices):
        await RentedGpuDropCheck().run(ctx)

    assert services.backend.report_rented_gpu_drop.await_args.kwargs["gpu_details"] is None


@pytest.mark.asyncio
async def test_a_whole_set_of_other_cards_is_posted_with_the_new_cards(context_factory):
    services = _services()
    new = [f"GPU-b0b{i}-0000-0000-0000-00000000000{i}" for i in range(8)]
    ctx = _ctx(context_factory, services, listed=new).model_copy(
        update={"runner": FakeRunner(_report("ok"))}
    )

    await RentedGpuDropCheck().run(ctx)

    call = services.backend.report_rented_gpu_drop.await_args
    assert FAULT_ANCHORED_MISSING in call.kwargs["faults"]
    assert call.kwargs["missing_uuids"] == sorted(UUIDS)
    assert call.kwargs["gpu_details"] == _details(new)


@pytest.mark.asyncio
async def test_a_pod_whose_reboot_failed_still_posts_the_new_cards(context_factory):
    services = _services()
    new = [f"GPU-b0b{i}-0000-0000-0000-00000000000{i}" for i in range(8)]
    ctx = _ctx(context_factory, services, listed=new, status="REBOOT_FAILED").model_copy(
        update={"runner": FakeRunner(_report("ok"))}
    )

    await RentedGpuDropCheck().run(ctx)

    call = services.backend.report_rented_gpu_drop.await_args
    assert FAULT_ANCHORED_MISSING in call.kwargs["faults"]
    assert call.kwargs["missing_uuids"] == sorted(UUIDS)
    assert call.kwargs["gpu_details"] == _details(new)


@pytest.mark.asyncio
async def test_a_whole_set_of_other_cards_is_posted_with_the_hosts_cpu_and_ram_counts(context_factory):
    # DAH-7143: the swap can be a move to a host with fewer cores; the backend recreates the pod with these
    services = _services()
    new = [f"GPU-b0b{i}-0000-0000-0000-00000000000{i}" for i in range(8)]
    host = {"cpu": {"count": 64}, "ram": {"total": 528_000_000.0}}
    ctx = _ctx(context_factory, services, listed=new, host=host).model_copy(
        update={"runner": FakeRunner(_report("ok"))}
    )

    await RentedGpuDropCheck().run(ctx)

    call = services.backend.report_rented_gpu_drop.await_args
    assert (call.kwargs["cpu_count"], call.kwargs["ram_total"]) == (64, 528_000_000)


@pytest.mark.asyncio
async def test_a_fault_with_every_anchored_card_listed_posts_no_host_counts(context_factory):
    services = _services()
    flags = [f"gpu 3 ({UUIDS[3]}): 1 uncorrected ECC error(s) since the driver loaded"]

    await _run_with_memory_read(context_factory, services, _report("flagged", flags=flags))

    call = services.backend.report_rented_gpu_drop.await_args
    assert (call.kwargs["cpu_count"], call.kwargs["ram_total"]) == (None, None)


@pytest.mark.asyncio
async def test_a_fault_with_every_anchored_card_listed_posts_no_cards(context_factory):
    services = _services()
    flags = [f"gpu 3 ({UUIDS[3]}): 1 uncorrected ECC error(s) since the driver loaded"]

    await _run_with_memory_read(context_factory, services, _report("flagged", flags=flags))

    assert services.backend.report_rented_gpu_drop.await_args.kwargs["gpu_details"] is None


def _at(*isos: str):
    """Patch the check's clock to return these cycle times in turn."""
    from datetime import datetime as real

    clock = patch.object(rented_gpu_drop, "datetime")
    mocked = clock.start()
    mocked.now.side_effect = [real.fromisoformat(iso) for iso in isos]
    return clock


@pytest.mark.asyncio
async def test_reports_carry_the_observation_time_and_a_retried_recovery_keeps_it(context_factory):
    t_fault, t_clean, t_retry = (
        "2026-11-02T10:00:00+00:00",
        "2026-11-02T10:05:00+00:00",
        "2026-11-02T10:10:00+00:00",
    )
    services = _services()
    clock = _at(t_fault, t_clean, t_retry)
    try:
        await RentedGpuDropCheck().run(_ctx(context_factory, services, listed=UUIDS[:7], count=7))
        services.backend.report_rented_gpu_drop.return_value = None  # the recovery goes unanswered
        await RentedGpuDropCheck().run(_ctx(context_factory, services, listed=UUIDS))
        services.backend.report_rented_gpu_drop.return_value = NOTIFIED
        await RentedGpuDropCheck().run(_ctx(context_factory, services, listed=UUIDS))
    finally:
        clock.stop()

    calls = services.backend.report_rented_gpu_drop.await_args_list
    assert [(c.kwargs["state"], c.kwargs["observed_at"]) for c in calls] == [
        ("fault", t_fault),
        ("recovered", t_clean),
        ("recovered", t_clean),
    ]


@pytest.mark.asyncio
async def test_a_restart_during_the_recovery_post_keeps_the_recovery_time(context_factory):
    times = [f"2026-11-02T10:{minute}:00+00:00" for minute in ("00", "05", "10")]
    services = _services()
    report = services.backend.report_rented_gpu_drop
    clock = _at(*times)
    try:
        await RentedGpuDropCheck().run(_ctx(context_factory, services, listed=UUIDS[:7], count=7))
        report.side_effect = asyncio.CancelledError
        with pytest.raises(asyncio.CancelledError):
            await RentedGpuDropCheck().run(_ctx(context_factory, services, listed=UUIDS))
        report.side_effect = None
        _restart_validator()
        await RentedGpuDropCheck().run(_ctx(context_factory, services, listed=UUIDS))
    finally:
        clock.stop()

    last = report.await_args_list[-1].kwargs
    assert (last["state"], last["observed_at"]) == ("recovered", times[1])


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [None, RentedGpuDropResponse(recorded=False, delivery="notify_failed")])
async def test_a_fault_never_recorded_is_delivered_before_the_recovery(context_factory, answer):
    # lio#2765 review: the card healed before the next faulty cycle, and a lone recovery credits nothing
    times = [f"2026-11-02T10:{minute}:00+00:00" for minute in ("00", "05", "10")]
    services = _services()
    report = services.backend.report_rented_gpu_drop
    clock = _at(*times)
    try:
        report.return_value = answer
        await RentedGpuDropCheck().run(_ctx(context_factory, services, listed=UUIDS[:7], count=7))
        await RentedGpuDropCheck().run(_ctx(context_factory, services, listed=UUIDS))
        report.return_value = NOTIFIED
        await RentedGpuDropCheck().run(_ctx(context_factory, services, listed=UUIDS))
    finally:
        clock.stop()

    sent = [c.kwargs for c in report.await_args_list]
    assert [(k["state"], k["first_seen_at"], k["observed_at"]) for k in sent] == [
        ("fault", times[0], times[0]),
        ("fault", times[0], times[0]),  # still not recorded, so the recovery waits
        ("fault", times[0], times[0]),
        ("recovered", times[0], times[1]),
    ]
    assert sent[0] == sent[1] == sent[2]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "listed, withheld, second",
    [
        # still swapped and cleared: this cycle's own report carries the cards
        ("new", None, ("fault", 1, "new")),
        ("new", "cards_withheld", ("fault", 1, None)),
        ("old", None, ("recovered", 1, None)),
    ],
)
async def test_a_replayed_swap_carries_no_cards(context_factory, listed, withheld, second):
    times = [f"2026-11-02T10:{minute}:00+00:00" for minute in ("00", "05", "10", "15")]
    sets = {"new": NEW_SET, "old": UUIDS}
    services = _services(answer=None)
    report = services.backend.report_rented_gpu_drop

    async def cycle(cards):
        ctx = _ctx(context_factory, services, listed=cards)
        await RentedGpuDropCheck().run(ctx.model_copy(update={"runner": FakeRunner(_report("ok"))}))

    clock = _at(*times)
    try:
        await cycle(NEW_SET)
        report.reset_mock()
        report.return_value = NOTIFIED
        with patch.object(rented_gpu_drop, "new_cards_withheld", return_value=withheld):
            await cycle(sets[listed])
    finally:
        clock.stop()

    state, at, cards = second
    assert [(c.kwargs["state"], c.kwargs["observed_at"], c.kwargs["gpu_details"]) for c in report.await_args_list] == [
        ("fault", times[0], None),
        (state, times[at], cards and _details(sets[cards])),
    ]


@pytest.mark.asyncio
async def test_a_swap_the_backend_did_not_answer_queues_at_most_one_repeat(context_factory):
    times = [f"2026-11-02T10:{minute}:00+00:00" for minute in ("00", "05", "10", "15")]
    services = _services(answer=None)
    report = services.backend.report_rented_gpu_drop
    clock = _at(*times)
    try:
        for up in (False, False, False, True):
            report.reset_mock()
            report.return_value = NOTIFIED if up else None
            ctx = _ctx(context_factory, services, listed=NEW_SET)
            await RentedGpuDropCheck().run(ctx.model_copy(update={"runner": FakeRunner(_report("ok"))}))
    finally:
        clock.stop()

    assert [(c.kwargs["observed_at"], c.kwargs["gpu_details"]) for c in report.await_args_list] == [
        (times[0], None),
        (times[3], _details(NEW_SET)),
    ]


@pytest.mark.asyncio
async def test_cards_refused_just_before_the_post_are_withheld_and_reported_again(context_factory):
    services = _services()
    report = services.backend.report_rented_gpu_drop
    sent = []
    for verdicts in ([None, None, "cards_withheld"], [None, None, None]):
        ctx = _ctx(context_factory, services, listed=NEW_SET)
        with patch.object(rented_gpu_drop, "new_cards_withheld", side_effect=verdicts):
            await RentedGpuDropCheck().run(ctx.model_copy(update={"runner": FakeRunner(_report("ok"))}))
        sent.append(report.await_args.kwargs["gpu_details"])

    assert sent == [None, _details(NEW_SET)]
    assert report.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("down_cycles", [2, 3, 4])
async def test_a_card_that_fails_again_before_the_fault_is_recorded_keeps_both_incidents(context_factory, down_cycles):
    t_fault, t_clean, t_again, t_clean_again, t_last = times = [
        f"2026-11-02T10:{minute}:00+00:00" for minute in ("00", "05", "10", "15", "20")
    ]
    services = _services()
    report = services.backend.report_rented_gpu_drop
    taken = []
    clock = _at(*times)
    try:
        for cycle, listed in enumerate([UUIDS[:7], UUIDS, UUIDS[:6], UUIDS, UUIDS]):
            up = cycle >= down_cycles
            report.return_value = NOTIFIED if up else None
            report.reset_mock()
            _restart_validator()  # the queue is in Redis, not only in this process
            await RentedGpuDropCheck().run(_ctx(context_factory, services, listed=listed, count=len(listed)))
            taken += [c.kwargs for c in report.await_args_list if up]
    finally:
        clock.stop()

    assert [(k["state"], k["first_seen_at"], k["observed_at"], k["visible_gpu_count"]) for k in taken] == [
        ("fault", t_fault, t_fault, 7),
        ("recovered", t_fault, t_clean, 0),
        ("fault", t_again, t_again, 6),
        ("recovered", t_again, t_clean_again, 0),
    ]
    assert not await services.redis.get(rented_gpu_drop._key(POD_ID))


@pytest.mark.asyncio
async def test_a_fault_that_changes_while_the_backend_is_down_is_replayed_change_by_change(context_factory):
    times = [f"2026-11-02T10:{minute}:00+00:00" for minute in ("00", "05", "10", "15")]
    services = _services(answer=None)
    report = services.backend.report_rented_gpu_drop
    clock = _at(*times)
    try:
        for listed in (UUIDS[:7], UUIDS[:7], UUIDS[:6]):
            await RentedGpuDropCheck().run(_ctx(context_factory, services, listed=listed, count=len(listed)))
        report.reset_mock()
        report.return_value = NOTIFIED
        await RentedGpuDropCheck().run(_ctx(context_factory, services, listed=UUIDS[:6], count=6))
    finally:
        clock.stop()

    assert [(c.kwargs["observed_at"], c.kwargs["visible_gpu_count"]) for c in report.await_args_list] == [
        (times[0], 7),
        (times[2], 6),
    ]


@pytest.mark.asyncio
async def test_a_replayed_fault_keeps_the_rental_count_it_was_seen_with(context_factory):
    mine, other = (
        RentedPod(pod_id=pod_id, container_name=f"container_{pod_id}", gpu_count=4, status="RUNNING")
        for pod_id in (POD_ID, "co-renter")
    )
    services = _services(answer=None)
    report = services.backend.report_rented_gpu_drop
    await RentedGpuDropCheck().run(_ctx(context_factory, services, listed=UUIDS[:7], count=7, pods=[mine, other]))
    report.reset_mock()
    report.return_value = NOTIFIED
    await RentedGpuDropCheck().run(_ctx(context_factory, services, listed=UUIDS, pods=[mine]))

    assert [(c.kwargs["state"], c.kwargs["rented_gpu_count"]) for c in report.await_args_list] == [
        ("fault", 8),
        ("recovered", 4),
    ]


@pytest.mark.asyncio
async def test_a_restart_during_the_first_fault_post_keeps_the_fault(context_factory):
    services = _services()
    report = services.backend.report_rented_gpu_drop
    report.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await RentedGpuDropCheck().run(_ctx(context_factory, services, listed=UUIDS[:7], count=7))
    _restart_validator()
    report.reset_mock(side_effect=True)
    await RentedGpuDropCheck().run(_ctx(context_factory, services, listed=UUIDS))

    assert _states(services) == ["fault", "recovered"]


@pytest.mark.asyncio
async def test_a_held_fault_that_heals_leaves_only_the_earlier_incident_to_deliver(context_factory):
    services = _services(answer=None)
    report = services.backend.report_rented_gpu_drop
    # one NVML error cut the rows short while the driver still counts every card: held for a second cycle
    held = {"listed": UUIDS[:7], "scrape_error": "NVMLError: Unknown Error"}
    for cards in ({"listed": UUIDS[:7], "count": 7}, {"listed": UUIDS}, held):
        await RentedGpuDropCheck().run(_ctx(context_factory, services, **cards))
    report.reset_mock()
    report.return_value = NOTIFIED
    await RentedGpuDropCheck().run(_ctx(context_factory, services, listed=UUIDS))

    assert _states(services) == ["fault", "recovered"]
    assert len({c.kwargs["first_seen_at"] for c in report.await_args_list}) == 1
    assert not await services.redis.get(rented_gpu_drop._key(POD_ID))


@pytest.mark.asyncio
async def test_the_backend_client_posts_observed_at():
    from unittest.mock import AsyncMock

    from neurons.validators.src.clients.backend_client import BackendClient

    client = BackendClient.__new__(BackendClient)
    client._signed_request = AsyncMock(return_value=None)
    kwargs = dict(
        state="recovered",
        executor_id="e",
        first_seen_at="t0",
        consecutive_cycles=1,
        expected_gpu_count=0,
        visible_gpu_count=0,
        missing_uuids=[],
        nvml_error_code=None,
        faults=[],
        pod_gpu_count=8,
        rented_gpu_count=8,
        nvml_gpu_count=8,
    )
    await client.report_rented_gpu_drop(POD_ID, observed_at="t1", **kwargs)
    assert client._signed_request.await_args.kwargs["json_data"]["observed_at"] == "t1"
    await client.report_rented_gpu_drop(POD_ID, **kwargs)
    assert "observed_at" not in client._signed_request.await_args.kwargs["json_data"]


DUPLICATE_LISTED = UUIDS[:7] + [UUIDS[0]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cycles_before", "dropped", "replays", "posted"),
    [
        (0, False, False, False),
        (0, True, False, False),
        (1, False, False, True),
        (1, True, False, True),
        # were it replayed, one observation would count as two cycles and post a fault seen once
        (0, True, True, True),
    ],
)
async def test_one_cycle_advances_consecutive_cycles_at_most_once(
    context_factory, monkeypatch, cycles_before, dropped, replays, posted
):
    # review r4481978335: a session that drops during the mark write must not count the observation twice
    import asyncssh
    from unittest.mock import MagicMock
    from neurons.validators.src.services.task.pipeline import Pipeline

    def session(closed):
        ssh = MagicMock(spec=asyncssh.SSHClientConnection)
        ssh.is_closed.return_value = closed
        return ssh

    defaults = type(rented_gpu_drop.settings)(_env_file=None)
    services = _services()
    monkeypatch.setattr(rented_gpu_drop, "settings", defaults)
    if replays:  # the real check says False
        monkeypatch.setattr(RentedGpuDropCheck, "replays_after_session_drop", True)
    for _ in range(cycles_before):
        await RentedGpuDropCheck().run(_ctx(context_factory, services, listed=DUPLICATE_LISTED))
    services.backend.report_rented_gpu_drop.reset_mock()
    ctx = _ctx(context_factory, services, listed=DUPLICATE_LISTED).model_copy(update={"ssh": session(dropped)})

    async def reconnect():
        return session(False)

    class _Sink:
        async def emit(self, event):
            pass

    await Pipeline([RentedGpuDropCheck()], _Sink(), reconnect=reconnect).run(ctx)

    assert services.backend.report_rented_gpu_drop.await_count == (1 if posted else 0)


# --- a new set the identity check would refuse is reported without its cards, so the pod is not moved onto them -----


NEW_SET = [f"GPU-c0c{i}e5a1-4b2c-4d3e-8f4a-5b6c7d8e9f0{i}" for i in range(8)]
SERIALS = [f"165000000010{i}" for i in range(8)]
IDENTITY = "neurons.validators.src.services.task.checks.gpu_attestation_identity"


def _attest_ssh(rows: list[dict]):
    from types import SimpleNamespace

    from neurons.validators.src.services.task.checks.gpu_attestation_identity import ATTEST_MARKER

    async def run(cmd, *args, **kwargs):
        return SimpleNamespace(exit_status=0, stdout=ATTEST_MARKER + json.dumps(rows) + "\n", stderr="")

    return SimpleNamespace(run=run)


async def _post_new_set(context_factory, services, listed=NEW_SET, serials=None, enforce=False):
    """One cycle listing `listed` (NVML reading `serials` for NEW_SET, else nothing) on a host with CPU and RAM counts:
    the drop post and what the drop event saw."""
    update = {"runner": FakeRunner(_report("ok"))}
    if serials:
        update["ssh"] = _attest_ssh([{"uuid": u, "cert_rc": 3, "serial": s, "pci": None} for u, s in zip(NEW_SET, serials)])
    host = {"cpu": {"count": 64}, "ram": {"total": 528_000_000.0}}
    ctx = _ctx(context_factory, services, listed=listed, host=host).model_copy(update=update)
    with patch(f"{IDENTITY}.settings") as s:
        s.DRY_RUN = False
        s.GPU_ATTESTATION_IDENTITY_ENFORCEMENT_ENABLED = enforce
        s.CC_VBIOS_MINIMUMS = {}
        s.CC_VBIOS_MINIMUM_ENFORCEMENT_ENABLED = False
        result = await RentedGpuDropCheck().run(ctx)
    return services.backend.report_rented_gpu_drop.await_args, result.event.what_we_saw or {}


async def _unreadable(keys):
    raise ConnectionError("redis down")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("listed", "serials", "pinned", "enforce", "fault"),
    [
        ([*NEW_SET[:7], "GPU-11111111-1111-1111-1111-111111111111"], None, None, False, "cards_withheld"),
        (NEW_SET, None, _unreadable, False, "identity_unread"),
        # a serial is NVML data: it withholds only under enforcement, as any finding
        (NEW_SET, [*SERIALS[:7], "1650000000042"], "1650000000042", True, "cards_withheld"),
        # one serial under two UUIDs, enforced: no refusal, a failed verdict
        (NEW_SET, [SERIALS[0], *SERIALS[:7]], None, True, "cards_withheld"),
    ],
    ids=["filler-uuid", "unreadable-record", "card-known-under-another-uuid", "failed-enforced-verdict"],
)
async def test_a_new_set_the_identity_judgment_does_not_pass_is_reported_without_its_cards(
    context_factory, listed, serials, pinned, enforce, fault
):
    redis = FakeRedis()
    services = _services(redis=redis)
    if pinned is _unreadable:
        redis.mget = _unreadable
    elif pinned:  # a card's serial pinned under another UUID
        await redis.set(f"gpu_identity:serial:{pinned}", UUIDS[0])
    call, what = await _post_new_set(context_factory, services, listed, serials, enforce)
    assert FAULT_ANCHORED_MISSING in call.kwargs["faults"]
    assert (call.kwargs["gpu_details"], call.kwargs["cpu_count"], call.kwargs["ram_total"]) == (None, None, None)
    assert what.get("withheld_fault") == fault
    # judged only: the drop check writes no identity pass mark of its own
    assert not [key for key in redis.store if key.startswith("gpu_identity:pass:")]


@pytest.mark.asyncio
@pytest.mark.parametrize("judged", [None, "", ",".join(NEW_SET[:7])], ids=["unset", "empty", "one-card-short"])
async def test_new_cards_outside_the_judged_list_are_never_posted(context_factory, judged):
    services = _services()
    ctx = _ctx(context_factory, services, listed=NEW_SET)
    state = dataclasses.replace(ctx.state, gpu_uuids=judged)
    result = await RentedGpuDropCheck().run(
        ctx.model_copy(update={"runner": FakeRunner(_report("ok")), "state": state})
    )
    call = services.backend.report_rented_gpu_drop.await_args
    assert FAULT_ANCHORED_MISSING in call.kwargs["faults"]
    assert (call.kwargs["gpu_details"], call.kwargs["cpu_count"], call.kwargs["ram_total"]) == (None, None, None)
    assert result.event.what_we_saw["withheld_fault"] == "identity_unread"


@pytest.mark.asyncio
async def test_a_partial_scrape_posts_no_new_cards(context_factory):
    services = _services()
    ctx = _ctx(context_factory, services, listed=NEW_SET)
    specs = ctx.state.specs
    # as the scrape check calls it after a partial read: no UUID list on the state yet
    ctx = ctx.model_copy(
        update={"runner": FakeRunner(_report("ok")), "state": dataclasses.replace(ctx.state, gpu_uuids=None)}
    )
    await machine_spec_scrape._report_rented_gpu_loss(ctx, specs, gpu_details=specs["gpu"]["details"])
    call = services.backend.report_rented_gpu_drop.await_args
    assert FAULT_ANCHORED_MISSING in call.kwargs["faults"]
    assert call.kwargs["gpu_details"] is None


async def _held_by(redis, holder, *gpu_uuids, attested=True):
    """`gpu_uuids` anchored by the record `holder`, which passed its identity check just now (attesting them when
    `attested`)."""
    import time

    redis.store["gpu_anchor:holders_built"] = "1"
    for key in {*gpu_uuids, *(u.lower() for u in gpu_uuids)}:  # the listed and the lower-case spelling
        await redis.set(f"gpu_anchor:holder:{key}", holder)
    await redis.hset("verified_job_counts", holder, json.dumps({"count": 5, "uuids": ",".join(gpu_uuids)}))
    await redis.set(f"gpu_identity:pass:{holder}", str(time.time()))
    if attested:
        await redis.set(f"gpu_identity:attested:{holder}", json.dumps({u.lower(): [f"id-{u.lower()}", 4102444800] for u in gpu_uuids}))


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", [False, True], ids=["shadow", "enforce"])
async def test_a_new_set_another_nodes_anchor_holds_is_withheld_until_that_node_lets_it_go(context_factory, enforce):
    hotkey = "miner-hotkey"
    redis = FakeRedis()
    services = _services(redis=redis)
    # another record under the same hotkey: it holds the card against any listing while it passes
    await _held_by(redis, f"{hotkey}:executor-999", NEW_SET[3])
    # withheld in every mode; the check itself never fails the node
    withheld, _ = await _post_new_set(context_factory, services, NEW_SET, enforce=enforce)
    assert FAULT_ANCHORED_MISSING in withheld.kwargs["faults"]
    assert withheld.kwargs["gpu_details"] is None
    # the other node's hold is released (no identity pass within the release time): the next cycle posts the cards
    await redis.delete(f"gpu_identity:pass:{hotkey}:executor-999")
    posted, _ = await _post_new_set(context_factory, services, NEW_SET, enforce=enforce)
    assert services.backend.report_rented_gpu_drop.await_count == 2
    assert posted.kwargs["gpu_details"] == _details(NEW_SET)


@pytest.mark.asyncio
@pytest.mark.parametrize("attested", [False, True])
async def test_a_card_another_hotkeys_holder_never_attested_is_posted_at_once(context_factory, attested):
    redis = FakeRedis()
    services = _services(redis=redis)
    # nor one the holder attested: this listing attests no card, so nothing shows both list the same physical card
    await _held_by(redis, "other-hotkey:executor-999", NEW_SET[3], attested=attested)
    call, _ = await _post_new_set(context_factory, services, NEW_SET, enforce=True)
    assert call.kwargs["gpu_details"] == _details(NEW_SET)


@pytest.mark.asyncio
async def test_a_new_set_this_nodes_own_anchor_holds_is_posted_with_its_cards(context_factory):
    redis = FakeRedis()
    services = _services(redis=redis)
    await _held_by(redis, f"miner-hotkey:{default_executor().uuid}", *NEW_SET)
    call, _ = await _post_new_set(context_factory, services, NEW_SET)
    assert call.kwargs["gpu_details"] == _details(NEW_SET)


@pytest.mark.asyncio
async def test_a_card_of_the_nodes_own_anchor_another_record_is_indexed_for_still_moves_with_the_set(context_factory):
    # the index build gave this node's anchored card to another record that anchors it too: that is no claim
    redis = FakeRedis()
    services = _services(redis=redis)
    await _held_by(redis, "other-hotkey:executor-999", UUIDS[0])
    own = f"miner-hotkey:{default_executor().uuid}"
    await redis.hset("verified_job_counts", own, json.dumps({"uuids": ",".join(UUIDS)}))
    listed = [*NEW_SET[:7], UUIDS[0]]
    call, _ = await _post_new_set(context_factory, services, listed)
    assert FAULT_ANCHORED_MISSING in call.kwargs["faults"]
    assert call.kwargs["gpu_details"] == _details(listed)


@pytest.mark.asyncio
async def test_a_clean_swap_with_blank_serials_is_posted_on_its_first_cycle(context_factory):
    redis = FakeRedis()
    services = _services(redis=redis)
    await redis.set("gpu_identity:serial:[N/A]", UUIDS[0])  # a pin no blank serial may ever match
    call, _ = await _post_new_set(context_factory, services, serials=["[N/A]", "n/a", "", " N/A ", *SERIALS[4:]])
    assert services.backend.report_rented_gpu_drop.await_count == 1
    assert call.kwargs["gpu_details"] == _details(NEW_SET)
    # a clean judgement records nothing either: no pass mark, so the node holds no card before its own check passes
    assert not [key for key in redis.store if key.startswith("gpu_identity:pass:")]
