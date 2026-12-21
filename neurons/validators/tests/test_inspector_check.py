from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from helpers import FakeRedis, build_context_config, build_services, build_state
from neurons.validators.src.protocol.vc_protocol.compute_requests import PodExistedOnExecutorResponse
from neurons.validators.src.services.const import SECONDS_PER_BLOCK
from neurons.validators.src.services.inspector_validation_service import (
    InspectorValidationResponse,
)
from neurons.validators.src.services.task.checks import inspector as inspector_check
from neurons.validators.src.services.task.checks.inspector import InspectorRentedCheck
from neurons.validators.src.services.task.messages import InspectorMessages as Msg
from neurons.validators.src.services.task.messages import NodeAccountMessages
from neurons.validators.src.services.task.messages import TenantEnforcementMessages
from protocol.vc_protocol.compute_requests import (
    RentedExecutor,
    RentedExecutorsResponse,
    RentedPod,
)

from core.config import settings


class DummyInspectorService:
    def __init__(self, response: InspectorValidationResponse) -> None:
        self.response = response
        self.called = False

    async def validate_rented_executor(self, shell, ssh, executor, default_extra, *, sensor_attested=False):
        self.called = True
        self.sensor_attested = sensor_attested
        return self.response


def _rented_data(executor_uuid: str, container_id: str | None = None) -> RentedExecutorsResponse:
    return RentedExecutorsResponse(
        executors={
            executor_uuid: RentedExecutor(
                miner_hotkey="miner",
                executor_ip_address="127.0.0.1",
                executor_ip_port="22",
                pods=[
                    RentedPod(
                        pod_id="pod-1",
                        container_name="pod_pod-1",
                        container_id=container_id,
                    )
                ],
            )
        },
        banned_guids=[],
    )


def _inspector_context(context_factory, **overrides):
    return context_factory(
        config=build_context_config(),
        **overrides,
    )


def _healthy_report(**overrides: Any) -> dict:
    report = {
        "canary_ok": True,
        "health": {"collector_started_unix": 1},
        "findings": [],
        "summary": {"malicious": 0},
    }
    report.update(overrides)
    return report


@pytest.mark.asyncio
async def test_inspector_check_skips_without_customer_rented_pods(context_factory):
    service = DummyInspectorService(InspectorValidationResponse(report={}))
    rented_data = RentedExecutorsResponse(
        executors={},
        filler_containers_by_executor={"executor-123": "filler_1"},
        banned_guids=[],
    )
    ctx = _inspector_context(
        context_factory,
        services=build_services(inspector=service),
        state=build_state(rented_data=rented_data),
    )

    result = await InspectorRentedCheck().run(ctx)

    assert result.passed is True
    assert result.halt is False
    assert result.event.reason_code == Msg.SKIPPED.reason
    assert service.called is False


@pytest.mark.asyncio
async def test_inspector_check_logs_findings_without_score_change(context_factory):
    service = DummyInspectorService(
        InspectorValidationResponse(
            report={
                **_healthy_report(),
                "findings": [{"kind": "malicious-process"}],
                "summary": {"malicious": 1},
            }
        )
    )
    ctx = _inspector_context(
        context_factory,
        services=build_services(inspector=service),
        state=build_state(rented_data=_rented_data("executor-123")),
        score=0.42,
        job_score=0.24,
    )

    result = await InspectorRentedCheck().run(ctx)

    assert result.passed is True
    assert result.halt is False
    assert result.event.reason_code == Msg.MALICIOUS_FINDINGS.reason
    assert result.event.severity == "warning"
    assert result.event.what_we_saw["findings"] == [{"kind": "malicious-process"}]
    assert "score" not in result.updates
    assert "job_score" not in result.updates


@pytest.mark.asyncio
async def test_inspector_check_malicious_payload_persists_report(context_factory):
    report = {
        **_healthy_report(),
        "health": {
            "ok": True,
            "collector_started_unix": 1,
            "events_dropped": 0,
            "bytes_buffered": 0,
        },
        "findings": [{"kind": "malicious-process"}],
        "summary": {"findings": 1, "total_events_seen": 99},
    }
    service = DummyInspectorService(InspectorValidationResponse(report=report))
    ctx = _inspector_context(
        context_factory,
        services=build_services(inspector=service),
        state=build_state(rented_data=_rented_data("executor-123")),
    )

    result = await InspectorRentedCheck().run(ctx)

    assert result.event.reason_code == Msg.MALICIOUS_FINDINGS.reason
    assert "report" not in result.event.what_we_saw
    assert result.event.what_we_saw["summary"] == {"findings": 1, "total_events_seen": 99}
    assert result.event.what_we_saw["findings"] == [{"kind": "malicious-process"}]
    event = result.updates["state"].inspector_event
    assert event["outcome"] == "MALICIOUS"
    assert event["pod_ids"] == ["pod-1"]
    assert event["report"] == report
    assert event["error"] is None


@pytest.mark.asyncio
async def test_inspector_check_attaches_inspector_event_on_clean(context_factory):
    service = DummyInspectorService(InspectorValidationResponse(report=_healthy_report()))
    ctx = _inspector_context(
        context_factory,
        services=build_services(inspector=service),
        state=build_state(rented_data=_rented_data("executor-123")),
    )

    result = await InspectorRentedCheck().run(ctx)

    event = result.updates["state"].inspector_event
    assert event["outcome"] == "CLEAN"
    assert event["reason_code"] == Msg.CLEAN.reason
    assert event["job_batch_id"] == "batch-1"
    assert event["executor_id"] == "executor-123"
    assert event["report"]["canary_ok"] is True
    assert event["error"] is None


@pytest.mark.asyncio
async def test_inspector_check_attaches_inspector_event_on_error(context_factory):
    service = DummyInspectorService(
        InspectorValidationResponse(
            error="transport failed",
            diagnostics={"reason": Msg.FAILED_SSH_TRANSPORT.reason},
            message=Msg.FAILED_SSH_TRANSPORT,
        )
    )
    ctx = _inspector_context(
        context_factory,
        services=build_services(inspector=service),
        state=build_state(rented_data=_rented_data("executor-123")),
    )

    result = await InspectorRentedCheck().run(ctx)

    assert result.passed is True
    assert result.halt is False
    assert result.event.reason_code == Msg.FAILED_SSH_TRANSPORT.reason
    assert result.event.what_we_saw["error"] == "transport failed"
    event = result.updates["state"].inspector_event
    assert event["outcome"] == "ERROR"
    assert event["report"] is None
    assert event["error"]["error"] == "transport failed"
    assert event["context"] == {}


@pytest.mark.asyncio
async def test_inspector_check_skipped_has_no_inspector_event(context_factory):
    service = DummyInspectorService(InspectorValidationResponse(report={}))
    ctx = _inspector_context(
        context_factory,
        services=build_services(inspector=service),
        state=build_state(rented_data=RentedExecutorsResponse(executors={}, banned_guids=[])),
    )

    result = await InspectorRentedCheck().run(ctx)

    assert result.event.reason_code == Msg.SKIPPED.reason
    assert "state" not in result.updates


@pytest.mark.asyncio
async def test_inspector_check_warns_when_collector_started_recently(context_factory, monkeypatch):
    now = 1_700_000_000
    monkeypatch.setattr(
        "neurons.validators.src.services.task.checks.inspector.time.time",
        lambda: now,
    )
    service = DummyInspectorService(
        InspectorValidationResponse(
            report={
                "canary_ok": True,
                "health": {"collector_started_unix": now - 60},
                "findings": [],
                "summary": {"malicious": 0},
            }
        )
    )
    ctx = _inspector_context(
        context_factory,
        services=build_services(inspector=service),
        state=build_state(rented_data=_rented_data("executor-123")),
    )

    result = await InspectorRentedCheck().run(ctx)

    assert result.event.reason_code == Msg.COLLECTOR_RECENTLY_STARTED.reason
    assert result.event.severity == "warning"
    warnings = result.event.what_we_saw["warnings"]
    assert len(warnings) == 1
    assert warnings[0]["reason"] == "INSPECTOR_COLLECTOR_RECENTLY_STARTED"
    assert warnings[0]["collector_age_seconds"] == 60
    event = result.updates["state"].inspector_event
    assert event["outcome"] == "COLLECTOR_RECENTLY_STARTED"


@pytest.mark.asyncio
async def test_inspector_check_no_warning_when_collector_old_enough(context_factory, monkeypatch):
    now = 1_700_000_000
    threshold = settings.BLOCKS_FOR_JOB * SECONDS_PER_BLOCK
    monkeypatch.setattr(
        "neurons.validators.src.services.task.checks.inspector.time.time",
        lambda: now,
    )
    service = DummyInspectorService(
        InspectorValidationResponse(
            report={
                "canary_ok": True,
                "health": {"collector_started_unix": now - threshold},
                "findings": [],
                "summary": {"malicious": 0},
            }
        )
    )
    ctx = _inspector_context(
        context_factory,
        services=build_services(inspector=service),
        state=build_state(rented_data=_rented_data("executor-123")),
    )

    result = await InspectorRentedCheck().run(ctx)

    assert result.event.reason_code == Msg.CLEAN.reason
    assert "warnings" not in result.event.what_we_saw


@pytest.mark.asyncio
async def test_inspector_check_canary_failure_is_not_clean(context_factory):
    service = DummyInspectorService(
        InspectorValidationResponse(report=_healthy_report(canary_ok=False))
    )
    ctx = _inspector_context(
        context_factory,
        services=build_services(inspector=service),
        state=build_state(rented_data=_rented_data("executor-123")),
    )

    result = await InspectorRentedCheck().run(ctx)

    assert result.event.reason_code == Msg.CANARY_FAILED.reason
    assert result.event.what_we_saw["canary_ok"] is False
    event = result.updates["state"].inspector_event
    assert event["outcome"] == "CANARY_FAILED"


@pytest.mark.asyncio
async def test_inspector_check_collector_not_running(context_factory):
    service = DummyInspectorService(
        InspectorValidationResponse(
            report={
                "canary_ok": True,
                "health": {},
                "findings": [],
                "summary": {"malicious": 0},
            }
        )
    )
    ctx = _inspector_context(
        context_factory,
        services=build_services(inspector=service),
        state=build_state(rented_data=_rented_data("executor-123")),
    )

    result = await InspectorRentedCheck().run(ctx)

    assert result.event.reason_code == Msg.COLLECTOR_NOT_RUNNING.reason
    event = result.updates["state"].inspector_event
    assert event["outcome"] == "COLLECTOR_NOT_RUNNING"


NEVER_A_POD = "3b7ece63-1d2e-4f5a-9b6c-7d8e9f0a1b2c"


RENTED_CONTAINER_ID = "0123abcd"


def _ssh(presence: str) -> AsyncMock:
    """The rented pod `pod_pod-1` as `docker inspect` sees it: under its own name, gone, no answer, or a read that
    never ends."""
    ssh = AsyncMock()
    process = MagicMock()
    process.close = MagicMock()
    process.wait_closed = AsyncMock()
    if presence == "unclear":
        process.wait = AsyncMock(side_effect=TimeoutError())
    elif presence == "stalled":

        async def never_returns(*_args, **_kwargs):
            await asyncio.Event().wait()

        process.wait = AsyncMock(side_effect=never_returns)
    elif presence == "missing":
        process.wait = AsyncMock(
            return_value=MagicMock(exit_status=1, stdout="", stderr="Error: No such object: pod_pod-1")
        )
    else:
        process.wait = AsyncMock(
            return_value=MagicMock(exit_status=0, stdout=f"{RENTED_CONTAINER_ID}ef /pod_pod-1\n", stderr="")
        )
    ssh.create_process = AsyncMock(return_value=process)
    return ssh


def _off_platform_case(
    context_factory,
    container: str,
    *,
    existed: Any = False,
    presence: str = "present",
    probe_ids: tuple[str, ...] = (),
    redis_failing: bool = False,
    container_id: str | None = RENTED_CONTAINER_ID,
    command: str = "docker run alpine",
):
    report = {
        **_healthy_report(),
        "findings": [{"kind": "DockerRun", "host": True, "container": container, "command": command}],
        "summary": {"findings": 1},
    }
    redis = FakeRedis(failing=redis_failing)
    if probe_ids:
        redis.hashes["rental_probe_pods:executor-123"] = {pod_id: "miner" for pod_id in probe_ids}
    services = build_services(inspector=DummyInspectorService(InspectorValidationResponse(report=report)), redis=redis)
    if isinstance(existed, Exception):
        services.backend.get_pod_existed_on_executor.side_effect = existed
    else:
        services.backend.get_pod_existed_on_executor.return_value = (
            None if existed == "no-answer" else PodExistedOnExecutorResponse(existed=existed)
        )
    ctx = _inspector_context(
        context_factory,
        services=services,
        state=build_state(rented_data=_rented_data("executor-123", container_id)),
        ssh=_ssh(presence),
    )
    return ctx, services


@pytest.mark.parametrize(
    "container",
    ["pod_3b7ece63", f"pod_{NEVER_A_POD}"],
    ids=["id-is-not-a-pod-id", "no-backend-rows-and-no-probe-record"],
)
@pytest.mark.asyncio
async def test_a_pod_named_container_that_was_never_on_this_node_is_off_platform_not_malicious(
    context_factory, container
):
    ctx, services = _off_platform_case(context_factory, container)

    result = await InspectorRentedCheck().run(ctx)

    assert result.event.reason_code == Msg.CLEAN.reason
    assert result.updates["state"].inspector_event["outcome"] == "CLEAN"
    assert result.event.what_we_saw["verdict"]["off_platform_containers"] == [container]
    if container == f"pod_{NEVER_A_POD}":
        services.backend.get_pod_existed_on_executor.assert_awaited_once_with(NEVER_A_POD, "executor-123")


@pytest.mark.parametrize(
    "case",
    [
        {"probe_ids": (NEVER_A_POD,)},
        {"existed": True},
        {"existed": None},
        {"existed": "no-answer"},
        {"existed": TimeoutError()},
        {"redis_failing": True},
        {"presence": "missing"},
        {"presence": "unclear"},
        {"container_id": None},
    ],
    ids=[
        "left-from-a-probe-of-this-validator",
        "pod-was-on-this-node-before-a-move",
        "backend-records-cannot-tell",
        "lookup-failed",
        "lookup-timed-out",
        "probe-record-unreadable",
        "a-rented-pod-is-not-under-its-own-name",
        "rented-pod-presence-unclear",
        "rented-pod-has-no-recorded-container-id",
    ],
)
@pytest.mark.asyncio
async def test_a_pod_named_container_not_shown_to_be_off_platform_stays_a_provider_finding(context_factory, case):
    ctx, _ = _off_platform_case(context_factory, f"pod_{NEVER_A_POD}", **case)

    result = await InspectorRentedCheck().run(ctx)

    assert result.event.reason_code == Msg.MALICIOUS_FINDINGS.reason
    verdict = result.event.what_we_saw["verdict"]
    assert verdict["unmatched_containers"] == [f"pod_{NEVER_A_POD}"]
    # a container left from a probe is never taken for a rented pod either
    assert (verdict["affected_pod_ids"], verdict["off_platform_containers"]) == ([], [])


@pytest.mark.asyncio
async def test_an_unclear_presence_answer_alone_never_makes_a_round_malicious(context_factory):
    services = build_services(inspector=DummyInspectorService(InspectorValidationResponse(report=_healthy_report())))
    ctx = _inspector_context(
        context_factory,
        services=services,
        state=build_state(rented_data=_rented_data("executor-123")),
        ssh=_ssh("unclear"),
    )

    result = await InspectorRentedCheck().run(ctx)

    assert result.event.reason_code == Msg.CLEAN.reason
    ctx.ssh.create_process.assert_not_awaited()


@pytest.mark.parametrize("suffix", ["__prev", "__stopped"])
@pytest.mark.asyncio
async def test_the_rented_pods_own_parked_container_is_a_finding_on_that_pod(context_factory, suffix):
    ctx, services = _off_platform_case(context_factory, f"pod_pod-1{suffix}")

    result = await InspectorRentedCheck().run(ctx)

    assert result.event.reason_code == Msg.MALICIOUS_FINDINGS.reason
    verdict = result.event.what_we_saw["verdict"]
    assert (verdict["affected_pod_ids"], verdict["off_platform_containers"]) == (["pod-1"], [])
    services.backend.get_pod_existed_on_executor.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_parked_container_of_a_pod_that_was_on_this_node_stays_a_provider_finding(context_factory):
    ctx, services = _off_platform_case(context_factory, f"pod_{NEVER_A_POD}__prev", existed=True)

    result = await InspectorRentedCheck().run(ctx)

    assert result.event.reason_code == Msg.MALICIOUS_FINDINGS.reason
    assert result.event.what_we_saw["verdict"]["off_platform_containers"] == []
    services.backend.get_pod_existed_on_executor.assert_awaited_once_with(NEVER_A_POD, "executor-123")


@pytest.mark.parametrize(
    "container",
    ["volume_filler-7", f"volume_{NEVER_A_POD}"],
    ids=["volume-whose-name-holds-no-pod-id", "volume-with-no-backend-rows"],
)
@pytest.mark.asyncio
async def test_only_pod_named_containers_are_off_platform_candidates(context_factory, container):
    ctx, services = _off_platform_case(context_factory, container)

    result = await InspectorRentedCheck().run(ctx)

    assert result.event.reason_code == Msg.MALICIOUS_FINDINGS.reason
    assert result.event.what_we_saw["verdict"]["off_platform_containers"] == []
    services.backend.get_pod_existed_on_executor.assert_not_awaited()


async def _never_answers(*_args, **_kwargs):
    await asyncio.Event().wait()


@pytest.mark.parametrize("stalled", ["backend-lookup", "rented-pod-read", "rented-pod-open"])
@pytest.mark.asyncio
async def test_the_ownership_decision_ends_within_the_task_budget_and_keeps_the_finding(
    context_factory, monkeypatch, stalled
):
    ctx, services = _off_platform_case(
        context_factory, f"pod_{NEVER_A_POD}", presence="stalled" if stalled == "rented-pod-read" else "present"
    )
    if stalled == "backend-lookup":
        services.backend.get_pod_existed_on_executor.side_effect = _never_answers
    elif stalled == "rented-pod-open":
        async def open_late(_command):
            await asyncio.sleep(0.75)
            return ctx.ssh.create_process.return_value

        ctx.ssh.create_process.side_effect = open_late
    monkeypatch.setattr(
        inspector_check,
        "task_seconds_left",
        lambda _ctx: inspector_check._LATER_CHECKS_RESERVE_SECONDS + 1.5,
        raising=False,
    )

    result = await asyncio.wait_for(InspectorRentedCheck().run(ctx), timeout=5)

    assert result.passed
    assert result.event.reason_code == Msg.MALICIOUS_FINDINGS.reason
    assert result.event.what_we_saw["verdict"]["off_platform_containers"] == []
    if stalled == "backend-lookup":
        services.backend.get_pod_existed_on_executor.assert_awaited_once()
    else:
        process = ctx.ssh.create_process.return_value
        process.close.assert_called_once()
        process.wait_closed.assert_awaited_once()
        services.backend.get_pod_existed_on_executor.assert_not_awaited()


@pytest.mark.parametrize("stalled", ["open", "close"])
@pytest.mark.asyncio
async def test_an_unconfirmed_ssh_session_stops_later_checks_and_keeps_the_finding(context_factory, monkeypatch, stalled):
    ctx, services = _off_platform_case(context_factory, f"pod_{NEVER_A_POD}", presence="stalled")
    monkeypatch.setattr(inspector_check, "_OWNERSHIP_DECISION_SECONDS", 1.5)
    ctx.ssh.close = MagicMock()
    process = ctx.ssh.create_process.return_value
    opened = asyncio.Event()
    closed = asyncio.Event()
    process.close.side_effect = closed.set
    if stalled == "open":
        async def open_late(_command):
            await opened.wait()
            return process

        ctx.ssh.create_process.side_effect = open_late
    else:
        process.wait_closed.side_effect = _never_answers

    result = await asyncio.wait_for(InspectorRentedCheck().run(ctx), timeout=2)
    opened.set()
    await asyncio.wait_for(closed.wait(), timeout=1)

    assert not result.passed and result.fatal
    assert result.event.reason_code == TenantEnforcementMessages.EXECUTOR_TRANSPORT_UNREACHABLE.reason
    assert result.extra_events[0].reason_code == Msg.MALICIOUS_FINDINGS.reason
    assert result.updates["state"].inspector_event["outcome"] == "MALICIOUS"
    process.close.assert_called_once()
    # the steps that still run after a fatal result never wait on the stuck channel
    ctx.ssh.close.assert_called_once()
    assert "ssh" not in result.updates
    services.backend.get_pod_existed_on_executor.assert_not_awaited()


@pytest.mark.parametrize("fresh_presence", ["present", "stalled"])
@pytest.mark.asyncio
async def test_after_an_unconfirmed_ssh_session_the_checks_go_on_on_a_fresh_connection(
    context_factory, monkeypatch, fresh_presence
):
    ctx, services = _off_platform_case(context_factory, f"pod_{NEVER_A_POD}", presence="stalled")
    monkeypatch.setattr(inspector_check, "_OWNERSHIP_DECISION_SECONDS", 1.5)
    ctx.ssh.create_process.return_value.wait_closed.side_effect = _never_answers
    ctx.ssh.close = MagicMock()
    # a fresh connection whose read would stall too must not end the run before the rented node is scored
    fresh = _ssh(fresh_presence)
    fresh.create_process.return_value.wait_closed.side_effect = _never_answers
    ctx = ctx.model_copy(update={"reconnect": AsyncMock(return_value=fresh)})

    result = await asyncio.wait_for(InspectorRentedCheck().run(ctx), timeout=6)

    ctx.ssh.close.assert_called_once()
    ctx.reconnect.assert_awaited_once()
    # the optional decision is not read again, so the finding stays a provider finding
    assert result.passed and not result.fatal
    assert result.event.reason_code == Msg.MALICIOUS_FINDINGS.reason
    assert result.event.what_we_saw["verdict"]["off_platform_containers"] == []
    assert result.updates["ssh"] is fresh and result.updates["runner"].ssh is fresh
    fresh.create_process.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_fresh_connection_that_reaches_another_accounts_machine_ends_the_run(context_factory, monkeypatch):
    ctx, services = _off_platform_case(context_factory, f"pod_{NEVER_A_POD}", presence="stalled")
    monkeypatch.setattr(inspector_check, "_OWNERSHIP_DECISION_SECONDS", 1.5)
    ctx.ssh.create_process.return_value.wait_closed.side_effect = _never_answers
    ctx.ssh.close = MagicMock()
    # the second dial lands on a machine holding another host key than the one the portal recorded
    fresh = _ssh("present")
    fresh.close = MagicMock()
    other_key = MagicMock(export_public_key=MagicMock(return_value=b"ssh-ed25519 AAAAother"))
    fresh.get_server_host_key = MagicMock(return_value=other_key)
    executor = ctx.executor.model_copy(
        update={"address": "node.example.com", "expected_ssh_host_key": "ssh-ed25519 AAAAours"}
    )
    ctx = ctx.model_copy(update={"executor": executor, "reconnect": AsyncMock(return_value=fresh)})

    result = await asyncio.wait_for(InspectorRentedCheck().run(ctx), timeout=6)

    ctx.reconnect.assert_awaited_once()
    assert not result.passed and result.fatal
    assert result.event.reason_code == TenantEnforcementMessages.EXECUTOR_TRANSPORT_UNREACHABLE.reason
    assert [e.reason_code for e in result.extra_events] == [
        Msg.MALICIOUS_FINDINGS.reason,
        NodeAccountMessages.MISMATCH.reason,
    ]
    assert result.updates["node_account_passed"] is False
    # no later check runs on the other machine
    assert "ssh" not in result.updates and "runner" not in result.updates
    fresh.close.assert_called_once()


@pytest.mark.parametrize("reconnect", ["refused", "never-answers"])
@pytest.mark.asyncio
async def test_a_failed_or_stalled_reconnect_ends_the_run_within_the_task_budget(context_factory, monkeypatch, reconnect):
    ctx, services = _off_platform_case(context_factory, f"pod_{NEVER_A_POD}", presence="stalled")
    monkeypatch.setattr(inspector_check, "_OWNERSHIP_DECISION_SECONDS", 1.5)
    monkeypatch.setattr(
        inspector_check, "task_seconds_left", lambda _ctx: inspector_check._LATER_CHECKS_RESERVE_SECONDS + 1.5
    )
    # the reconnect gets about half a second of the task's time here
    monkeypatch.setattr(
        inspector_check, "_RECONNECT_RESULT_MARGIN_SECONDS", inspector_check._LATER_CHECKS_RESERVE_SECONDS + 1.0,
        raising=False,
    )
    ctx.ssh.create_process.return_value.wait_closed.side_effect = _never_answers
    ctx.ssh.close = MagicMock()
    ctx = ctx.model_copy(
        update={"reconnect": AsyncMock(side_effect=OSError() if reconnect == "refused" else _never_answers)}
    )

    result = await asyncio.wait_for(InspectorRentedCheck().run(ctx), timeout=6)

    ctx.reconnect.assert_awaited_once()
    ctx.ssh.close.assert_called_once()
    assert not result.passed and result.fatal
    assert result.event.reason_code == TenantEnforcementMessages.EXECUTOR_TRANSPORT_UNREACHABLE.reason
    assert result.extra_events[0].reason_code == Msg.MALICIOUS_FINDINGS.reason
    assert "ssh" not in result.updates


@pytest.mark.asyncio
async def test_a_command_on_a_rented_pods_raw_container_id_keeps_the_finding_on_that_pod(context_factory):
    ctx, _ = _off_platform_case(
        context_factory, f"pod_{NEVER_A_POD}", command=f"docker cp {RENTED_CONTAINER_ID}:/root/x /tmp/x"
    )

    result = await InspectorRentedCheck().run(ctx)

    assert result.event.reason_code == Msg.MALICIOUS_FINDINGS.reason
    verdict = result.event.what_we_saw["verdict"]
    assert (verdict["affected_pod_ids"], verdict["off_platform_containers"]) == (["pod-1"], [])


@pytest.mark.asyncio
async def test_no_second_ssh_read_starts_below_the_minimum_ownership_budget(context_factory, monkeypatch):
    ctx, services = _off_platform_case(context_factory, f"pod_{NEVER_A_POD}")
    pods = ctx.state.rented_data.executors[ctx.executor.uuid].pods
    pods.append(RentedPod(pod_id="pod-2", container_name="pod_pod-2", container_id="2345abcd"))
    monkeypatch.setattr(inspector_check, "_OWNERSHIP_DECISION_SECONDS", 1.1)
    process = ctx.ssh.create_process.return_value

    async def read_first():
        await asyncio.sleep(0.2)
        return process.wait.return_value

    process.wait.side_effect = read_first

    result = await InspectorRentedCheck().run(ctx)

    assert result.passed
    assert result.event.reason_code == Msg.MALICIOUS_FINDINGS.reason
    ctx.ssh.create_process.assert_awaited_once()
    services.backend.get_pod_existed_on_executor.assert_not_awaited()


@pytest.mark.asyncio
async def test_no_ownership_lookups_start_when_the_task_budget_is_spent(context_factory, monkeypatch):
    ctx, services = _off_platform_case(context_factory, f"pod_{NEVER_A_POD}")
    monkeypatch.setattr(inspector_check, "task_seconds_left", lambda _ctx: 1.0, raising=False)

    result = await InspectorRentedCheck().run(ctx)

    assert result.event.reason_code == Msg.MALICIOUS_FINDINGS.reason
    ctx.ssh.create_process.assert_not_awaited()
    services.backend.get_pod_existed_on_executor.assert_not_awaited()
