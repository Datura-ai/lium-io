"""DAH-5395: a run ended by a failure in REASONS_THAT_HIDE_AT_ONCE hides the node until a cycle passes."""

from unittest.mock import AsyncMock, MagicMock, patch

import asyncssh
import pytest
from datura.requests.miner_requests import ExecutorSSHInfo
from payload_models.payloads import MinerJobRequestPayload
from services.task.availability import (
    EXPECTED_IMAGE_UNREAD,
    REASONS_THAT_HIDE_AT_ONCE,
    AvailabilityErrorCode,
    ReachSource,
    ReachTarget,
    RunningOutageTally,
    availability_errors,
    build_availability_event,
    build_ssh_unreachable_event,
    failed_check_event,
    run_availability_errors,
    silence_availability_errors_on_our_own_outage,
)
from services.task.models import JobResult, build_msg
from services.task.service import TaskService


def _event(check_id: str, reason: str = "SOME_REASON", severity: str = "error"):
    return build_msg(event="x", reason=reason, severity=severity, impact="x", check_id=check_id)


def _errors_the_service_sends(ok: bool, events: list) -> list[dict]:
    # the same composition as TaskService.create_task
    failed = failed_check_event(ok, events)
    return [
        e.model_dump(mode="json")
        for e in availability_errors([*events, failed] if failed else events)
    ]


HIDES_AT_ONCE = [
    ("gpu.validate.model", "GPU_DETAILS_MISMATCH"),
    ("gpu.validate.fingerprint", "GPU_UUID_CHANGED"),
    ("gpu.validate.nvlink_fault", "NVLINK_FAULT"),
    ("executor.validate.rental_probe", "RENTAL_PROBE_NOT_YET_PROVEN"),
    ("executor.validate.login_user", "LOGIN_USER_NOT_ROOT"),
    ("executor.validate.image_version", "EXECUTOR_IMAGE_UNOFFICIAL"),
]


def test_the_allowlist_is_exactly_these_reasons() -> None:
    assert REASONS_THAT_HIDE_AT_ONCE == {reason for _, reason in HIDES_AT_ONCE}


@pytest.mark.parametrize(("check_id", "reason"), HIDES_AT_ONCE)
def test_an_allowlisted_failure_hides_the_node(check_id, reason) -> None:
    events = [_event("gpu.scrape.machine_spec", "OK", "info"), _event(check_id, reason)]

    errors = _errors_the_service_sends(False, events)

    assert [e["reason_code"] for e in errors] == [AvailabilityErrorCode.VERIFICATION_FAILED]
    assert errors[0]["reach_source"] == "validator"
    assert errors[0]["reach_target"] == "node"
    assert errors[0]["what_we_saw"] == {"failed_check": check_id, "failed_reason": reason}


@pytest.mark.parametrize(
    ("check_id", "reason"),
    [
        ("gpu.validate.verifyx", "VERIFYX_FAILED"),
        ("executor.validate.ports", "INSUFFICIENT_PORTS"),
        ("gpu.validate.usage", "GPU_USAGE_HIGH"),
        ("gpu.scrape.machine_spec", "SCRAPE_TIMEOUT"),
        ("executor.validate.sysbox", "SYSBOX_REQUIRED_MISSING"),
        ("executor.validate.storage", "STORAGE_LIMIT_REQUIRED"),
        ("gpu.validate.fingerprint", "GPU_MISSING"),
        ("executor.validate.duplicate", "SOME_REASON"),
    ],
)
def test_any_other_failure_no_longer_hides_the_node(check_id, reason) -> None:
    events = [_event("gpu.scrape.machine_spec", "OK", "info"), _event(check_id, reason)]

    assert failed_check_event(False, events) is None
    assert _errors_the_service_sends(False, events) == []


def test_an_allowlisted_reason_earlier_in_the_run_does_not_count() -> None:
    # only the event that ended the run decides
    events = [
        _event("gpu.validate.model", "GPU_DETAILS_MISMATCH", "info"),
        _event("gpu.validate.verifyx", "VERIFYX_FAILED"),
    ]

    assert _errors_the_service_sends(False, events) == []


def test_a_policy_score_zero_keeps_the_node_listed() -> None:
    # a run that completes with score 0 is ok=True
    events = [
        _event("gpu.validate.verifyx", "OK", "info"),
        _event("score", "SCORING_EXCLUDED", "warning"),
    ]

    assert failed_check_event(True, events) is None
    assert _errors_the_service_sends(True, events) == []


def test_a_check_that_already_reported_an_availability_error_is_not_doubled() -> None:
    lost = build_availability_event(
        code=AvailabilityErrorCode.GPU_LOST,
        reach_source=ReachSource.VALIDATOR,
        reach_target=ReachTarget.GPU,
        event_text="lost",
        impact="x",
        remediation="x",
        what_we_saw={},
    )

    errors = _errors_the_service_sends(False, [lost])

    assert [e["reason_code"] for e in errors] == ["GPU_LOST"]


def test_the_next_pass_clears_it() -> None:
    assert _errors_the_service_sends(
        False, [_event("gpu.validate.fingerprint", "GPU_UUID_CHANGED")]
    )
    # an empty list (not None) is what makes the backend clear the stored entry
    assert _errors_the_service_sends(True, [_event("score", "OK", "info")]) == []


def _result(errors):
    return JobResult(
        executor_info=ExecutorSSHInfo(
            uuid="node",
            address="10.0.0.5",
            port=8080,
            ssh_username="root",
            ssh_port=2200,
            python_path="/usr/bin/python3",
            root_dir="/root/app",
        ),
        score=0,
        job_score=0,
        job_batch_id="b",
        log_status="info",
        log_text="",
        gpu_model=None,
        gpu_count=0,
        availability_errors=errors,
    )


@pytest.mark.parametrize("reason", sorted(REASONS_THAT_HIDE_AT_ONCE))
def test_most_of_a_cycle_failing_a_listed_reason_is_not_silenced(reason: str) -> None:
    failed = _errors_the_service_sends(False, [_event("gpu.validate.x", reason)])
    results = [_result(list(failed)) for _ in range(8)] + [_result([]) for _ in range(2)]

    assert silence_availability_errors_on_our_own_outage(results) == 0
    assert all(r.availability_errors == failed for r in results[:8])


def test_most_of_a_cycle_failing_the_connect_is_still_treated_as_our_own_outage() -> None:
    unreachable = build_availability_event(
        code=AvailabilityErrorCode.EXECUTOR_SSH_UNREACHABLE,
        reach_source=ReachSource.VALIDATOR,
        reach_target=ReachTarget.EXECUTOR_SSH,
        event_text="x",
        impact="x",
        remediation="x",
        what_we_saw={},
    )
    unreachable_errors = _errors_the_service_sends(False, [unreachable])
    results = [_result(list(unreachable_errors)) for _ in range(8)]
    results += [_result([]) for _ in range(2)]

    assert silence_availability_errors_on_our_own_outage(results) == 10
    assert all(r.availability_errors is None for r in results)


# --- through TaskService.create_task -------------------------------------------------------------


class _Shell:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _service(pipeline_run=None, build_context_error=None) -> TaskService:
    service = TaskService.__new__(TaskService)
    service.held_resets = {}
    service.redis_service = MagicMock()
    service.ssh_service = MagicMock()
    service.ssh_service.decrypt_payload = MagicMock(return_value="key")
    service.attestation_service = MagicMock()
    service.attestation_service.prepare_host_policy = AsyncMock(
        return_value=MagicMock(
            known_hosts=None,
            attestation_digest=None,
            tee_type=None,
            gpu_attestation_passed=None,
            attestation_passed=False,
        )
    )
    service.pipeline_factory = MagicMock()
    service.pipeline_factory.build_context = AsyncMock(side_effect=build_context_error)
    service.pipeline_factory.build_pipeline.return_value.run = AsyncMock(return_value=pipeline_run)
    return service


async def _create_task(service: TaskService) -> JobResult:
    miner = MinerJobRequestPayload(
        job_batch_id="b",
        miner_hotkey="5Miner",
        miner_coldkey="5Cold",
        miner_address="10.0.0.5",
        miner_port=8080,
        executors=[],
    )
    handled = _result([])
    with (
        patch("services.task.service.InteractiveShellService", return_value=_Shell()),
        patch("services.task.service.PipelineFactory.takes_fast_path", return_value=False),
        patch("services.task.service.ResultHandler") as handler,
    ):
        handler.return_value.handle_result = AsyncMock(return_value=handled)
        return await service.create_task(
            miner_info=miner,
            executor_info=handled.executor_info,
            keypair=MagicMock(ss58_address="5Val"),
            private_key="key",
            public_key="pub",
            encrypted_files=MagicMock(),
            rented_data=MagicMock(),
            default_docker_image_digests={},
        )


@pytest.mark.asyncio
async def test_create_task_hides_a_node_on_an_allowlisted_failure() -> None:
    run = (
        False,
        [_event("gpu.validate.fingerprint", "GPU_UUID_CHANGED")],
        MagicMock(success=False),
    )

    result = await _create_task(_service(pipeline_run=run))

    assert [e["reason_code"] for e in result.availability_errors] == ["VERIFICATION_FAILED"]
    assert (
        result.availability_errors[0]["what_we_saw"]["failed_check"] == "gpu.validate.fingerprint"
    )


@pytest.mark.asyncio
async def test_create_task_keeps_a_node_listed_on_any_other_failure() -> None:
    # None, not []: the node keeps its stored listing state, so a node with nothing stored stays listed
    run = (False, [_event("gpu.validate.verifyx", "VERIFYX_FAILED")], MagicMock(success=False))

    result = await _create_task(_service(pipeline_run=run))

    assert result.availability_errors is None


def _ctx():
    node = MagicMock(success=False, pipeline_id="p", default_extra={})
    node.executor.uuid = "node"
    return node


@pytest.mark.parametrize(
    ("check_id", "reason"),
    [
        ("gpu.validate.verifyx", "VERIFYX_FAILED"),
        ("executor.validate.disk_space", "DISK_FREE_TOO_LOW"),
        ("executor.validate.disk_space", "DISK_TOO_FULL"),
        ("gpu.validate.capability", "SOME_REASON"),
        ("gpu.post_rental_recheck", "SOME_REASON"),
    ],
)
@pytest.mark.asyncio
async def test_a_fatal_failure_before_the_hold_rereads_keeps_the_stored_holds(check_id, reason) -> None:
    """A stored hold (model mismatch, GPU-loss load test, NVLink fault) is re-read only by the checks that end with the
    NVLink check; a run that failed before them sent [] and so cleared a hold nothing had re-read."""
    events = [_event("gpu.scrape.machine_spec", "OK", "info"), _event(check_id, reason)]

    result = await _create_task(_service(pipeline_run=(False, events, _ctx())))

    assert result.availability_errors is None


@pytest.mark.asyncio
async def test_a_failure_after_the_hold_rereads_still_sends_an_empty_list() -> None:
    events = [
        _event("gpu.validate.nvlink_fault", "NVLINK_UNKNOWN", "info"),
        _event("executor.validate.rental_probe", "SOME_REASON"),
    ]

    result = await _create_task(_service(pipeline_run=(False, events, _ctx())))

    assert result.availability_errors == []


@pytest.mark.asyncio
async def test_a_hide_at_once_failure_before_the_rereads_still_hides() -> None:
    events = [_event("gpu.validate.fingerprint", "GPU_UUID_CHANGED")]

    result = await _create_task(_service(pipeline_run=(False, events, _ctx())))

    assert [e["reason_code"] for e in result.availability_errors] == ["VERIFICATION_FAILED"]


@pytest.mark.parametrize("ending_reason", ["VERIFYX_FAILED", "GPU_LOST_POD_UNREAD"])
@pytest.mark.asyncio
async def test_a_gpu_loss_hold_whose_load_test_never_ran_is_published_after_an_early_failure(ending_reason) -> None:
    # the scrape ended the hold, its load test never ran: the waiting hold goes out, also after a keep-stored reason
    from services.task.messages import GpuLossHoldMessages

    events = [
        _event("gpu.loss_hold", GpuLossHoldMessages.CLEAN_AGAIN.reason, "info"),
        _event("gpu.validate.verifyx", ending_reason),
    ]

    result = await _create_task(_service(pipeline_run=(False, events, _ctx())))

    assert [e["reason_code"] for e in result.availability_errors] == ["GPU_LOST"]
    # fixed provider-facing text, no internal check id
    assert result.availability_errors[0]["what_we_saw"]["load_test"] == "not run: validation stopped before the GPU load test"
    assert result.reached_the_node is True


@pytest.mark.asyncio
async def test_a_gpu_loss_recheck_that_failed_is_reported_once() -> None:
    # the failed recheck already reported the loss; the waiting entry would add a second, contradictory GPU_LOST
    from services.task.messages import GpuLossHoldMessages

    failed_recheck = build_availability_event(
        code=AvailabilityErrorCode.GPU_LOST,
        reach_source=ReachSource.VALIDATOR,
        reach_target=ReachTarget.GPU,
        event_text="lost",
        impact="x",
        remediation="x",
        what_we_saw={"load_test": "POST_RENTAL_GPU_RECHECK_FAILED"},
    )
    events = [_event("gpu.loss_hold", GpuLossHoldMessages.CLEAN_AGAIN.reason, "info"), failed_recheck]

    result = await _create_task(_service(pipeline_run=(False, events, _ctx())))

    assert [e["what_we_saw"].get("load_test") for e in result.availability_errors] == ["POST_RENTAL_GPU_RECHECK_FAILED"]


@pytest.mark.asyncio
async def test_a_lost_session_that_sends_entries_keeps_the_unproven_hold(monkeypatch) -> None:
    # the entries replace the stored list, so a node no probe has proven gets its hold with them
    from services.task.checks import rental_probe
    from services.task.checks.rental_probe import RentalProbeCheck
    from services.task.messages import TenantEnforcementMessages

    async def held(ctx):
        return True

    monkeypatch.setattr(rental_probe, "_held_unproven", held)
    monkeypatch.setattr(rental_probe, "rental_of_this_node", lambda ctx: None)
    unverified = build_availability_event(
        code=AvailabilityErrorCode.NODE_ACCOUNT_UNVERIFIED,
        reach_source=ReachSource.VALIDATOR,
        reach_target=ReachTarget.NODE,
        event_text="x",
        impact="x",
        remediation="x",
        what_we_saw={},
    )
    lost = _event("executor.validate.node_account", TenantEnforcementMessages.EXECUTOR_TRANSPORT_UNREACHABLE.reason)
    service = _service(pipeline_run=(False, [unverified, lost], _ctx()))
    service.pipeline_factory.build_checks.return_value = [RentalProbeCheck()]

    result = await _create_task(service)

    assert [e["reason_code"] for e in result.availability_errors] == ["NODE_ACCOUNT_UNVERIFIED", "VERIFICATION_FAILED"]
    assert result.availability_errors[1]["what_we_saw"]["failed_reason"] == "RENTAL_PROBE_NOT_YET_PROVEN"
    assert result.reached_the_node is False


@pytest.mark.asyncio
async def test_a_lost_session_whose_only_entry_is_the_gpu_loss_wait_keeps_the_unproven_hold(monkeypatch) -> None:
    # review at fdc0802: SSH lost after the GPU recovery, before the load test and the probe. The wait entry alone
    # replaces the stored list, so the hold must go with it
    from services.task.checks import rental_probe
    from services.task.checks.rental_probe import RentalProbeCheck
    from services.task.messages import GpuLossHoldMessages, TenantEnforcementMessages

    async def held(ctx):
        return True

    monkeypatch.setattr(rental_probe, "_held_unproven", held)
    monkeypatch.setattr(rental_probe, "rental_of_this_node", lambda ctx: None)
    events = [
        _event("gpu.loss_hold", GpuLossHoldMessages.CLEAN_AGAIN.reason, "info"),
        _event("executor.validate.port_connectivity", TenantEnforcementMessages.EXECUTOR_TRANSPORT_UNREACHABLE.reason),
    ]
    service = _service(pipeline_run=(False, events, _ctx()))
    service.pipeline_factory.build_checks.return_value = [RentalProbeCheck()]

    result = await _create_task(service)

    assert [e["reason_code"] for e in result.availability_errors] == ["GPU_LOST", "VERIFICATION_FAILED"]
    assert result.availability_errors[1]["what_we_saw"]["failed_reason"] == "RENTAL_PROBE_NOT_YET_PROVEN"


def test_a_reached_node_that_keeps_its_stored_list_counts_in_the_outage_share() -> None:
    # four connect failures and one node reached whose run stopped before the re-reads (None): five readings, so the
    # four are our own outage, not four nodes to hide
    unreachable = build_ssh_unreachable_event(executor_uuid="n", host="192.0.2.10", port=2200, error="refused")
    failed = _errors_the_service_sends(False, [unreachable])
    reached = _result(None)
    reached.reached_the_node = True
    results = [_result(list(failed)) for _ in range(4)] + [reached]

    # the early tally leaves the kept result out: four readings are too few to trust, so nothing is published early
    tally = RunningOutageTally(results[0].job_batch_id)
    assert tally.add([r.model_copy() for r in results]) == [] and tally.checked_count == 4

    assert silence_availability_errors_on_our_own_outage(results) == 5
    assert all(r.availability_errors is None for r in results)
    assert "reached_the_node" not in reached.model_dump()


@pytest.mark.asyncio
async def test_a_reached_node_whose_image_went_unread_still_counts_in_the_outage_share() -> None:
    # a completed run whose image went unread keeps the stored list (None) and still counts as reached:
    # five connect failures beside six such runs are a minority, so they stay published, not silenced as our own outage
    unread = _event("executor.validate.image", "OK", "info").model_copy(
        update={"what_we_saw": {EXPECTED_IMAGE_UNREAD: True}}
    )
    reached = await _create_task(_service(pipeline_run=(True, [unread], MagicMock(success=True))))
    assert reached.availability_errors is None and reached.reached_the_node is True

    unreachable = build_ssh_unreachable_event(executor_uuid="n", host="192.0.2.10", port=2200, error="refused")
    failed = _errors_the_service_sends(False, [unreachable])
    results = [_result(list(failed)) for _ in range(5)] + [reached.model_copy() for _ in range(6)]

    assert silence_availability_errors_on_our_own_outage(results) == 0
    assert all(r.availability_errors == failed for r in results[:5])


@pytest.mark.parametrize("snapshot", ["none", "no-digest"])
@pytest.mark.asyncio
async def test_a_completed_run_that_could_not_read_the_released_image_keeps_the_stored_list(snapshot) -> None:
    # the image check's own skip, through the service: only a run that read the image may lift an image hold
    from types import SimpleNamespace

    from services.executor_image_policy import build_expected_image_snapshot
    from services.task.checks.executor_image import ExecutorImageCheck

    from tests.helpers import build_context_config, build_state, make_context

    context = make_context(
        config=build_context_config(
            executor_image_snapshot=None if snapshot == "none" else build_expected_image_snapshot(None)
        ),
        state=build_state(specs={"docker": {"containers": []}}, rented_data=SimpleNamespace(executors={})),
    )
    check = await ExecutorImageCheck().run(context)
    assert check.passed is True and check.event.reason_code == "EXECUTOR_IMAGE_SKIPPED"

    result = await _create_task(_service(pipeline_run=(True, [check.event], _ctx())))

    assert result.availability_errors is None


@pytest.mark.asyncio
async def test_create_task_keeps_a_policy_score_zero_listed() -> None:
    run = (True, [_event("score", "SCORING_EXCLUDED", "warning")], MagicMock(success=True))

    result = await _create_task(_service(pipeline_run=run))

    assert result.availability_errors == []


@pytest.mark.asyncio
async def test_create_task_keeps_a_node_listed_when_its_shell_dies_under_the_run() -> None:
    result = await _create_task(_service(build_context_error=asyncssh.ConnectionLost("lost")))

    assert result.availability_errors == []
    assert result.failure_reason_code == "EXECUTOR_TRANSPORT_UNREACHABLE"


@pytest.mark.parametrize(
    "error", [RuntimeError("redis down"), ConnectionError("backend call"), TimeoutError()]
)
@pytest.mark.asyncio
async def test_create_task_says_nothing_against_the_node_for_our_own_errors(error) -> None:
    result = await _create_task(_service(build_context_error=error))

    assert result.availability_errors == []


def test_a_run_stopped_on_an_unread_pod_with_no_errors_sends_none_so_stored_restrictions_stay() -> None:
    events = [_event("gpu.scrape.machine_spec", "OK", "info"), _event("gpu.validate.loss_hold", "GPU_LOST_POD_UNREAD", "warning")]

    assert run_availability_errors(False, events) is None


def test_a_run_ended_on_an_unconfirmed_library_mismatch_sends_none_so_stored_restrictions_stay() -> None:
    # DAH-7050: the run stops before the checks that re-read the stored restrictions
    events = [_event("gpu.scrape.machine_spec", "OK", "info"), _event("gpu.validate.nvml_digest", "NVML_DIGEST_UNREAD", "warning")]

    assert run_availability_errors(False, events) is None


def test_a_run_ended_on_a_foreign_gpu_process_sends_none_so_stored_restrictions_stay() -> None:
    # the GPU usage check is fatal and runs before the checks that re-read the stored restrictions
    events = [_event("gpu.scrape.machine_spec", "OK", "info"), _event("gpu.validate.usage", "GPU_FOREIGN_PROCESS")]

    assert run_availability_errors(False, events) is None


def test_a_run_stopped_on_an_unread_pod_keeps_the_errors_it_collected() -> None:
    unreachable = build_ssh_unreachable_event(executor_uuid="node-9", host="192.0.2.10", port=2200, error="refused")
    events = [unreachable, _event("gpu.validate.loss_hold", "GPU_LOST_POD_UNREAD", "warning")]

    errors = run_availability_errors(False, events)

    assert [e["reason_code"] for e in errors] == [unreachable.reason_code]


def test_any_other_run_still_sends_an_empty_list() -> None:
    events = [_event("gpu.scrape.machine_spec", "OK", "info"), _event("gpu.validate.model", "SOME_REASON")]

    assert run_availability_errors(False, events) == []
    assert run_availability_errors(True, events[:1]) == []


@pytest.mark.parametrize(
    ("check_id", "reason"),
    [
        ("executor.validate.port", "EXECUTOR_TRANSPORT_UNREACHABLE"),
        # 2677-06: the filler's SSH lost under the rental verification is a lost session too, not a reading
        ("executor.validate.rental_verification", "FILLER_TRANSPORT_UNREACHABLE"),
    ],
)
@pytest.mark.asyncio
async def test_a_lost_session_before_the_rental_probe_keeps_the_stored_restrictions(monkeypatch, check_id, reason) -> None:
    """lio#2496 review: the unproven-node hold was added before the DAH-5718 lost-session rule, so a run whose
    session died before the probe sent [hold] (replacing the stored restrictions) instead of None."""
    from services.task.checks import rental_probe
    from services.task.checks.rental_probe import RentalProbeCheck

    async def never_passed(ctx):
        return rental_probe._NEVER_PASSED

    monkeypatch.setattr(rental_probe, "_unproven_standing", never_passed)
    monkeypatch.setattr(rental_probe, "rental_of_this_node", lambda ctx: None)
    lost = _event(check_id, reason)
    node = MagicMock(success=False, pipeline_id="p", default_extra={})
    node.executor.uuid = "node"
    service = _service(pipeline_run=(False, [lost], node))
    service.pipeline_factory.build_checks.return_value = [RentalProbeCheck()]

    result = await _create_task(service)

    assert result.availability_errors is None
    # not a reading: the lost session may be the outage itself
    assert result.reached_the_node is False
    # the same run with an empty list (any other early end) does get the hold
    held = await rental_probe.with_the_unproven_hold(node, [RentalProbeCheck()], [lost], [])
    assert [e["reason_code"] for e in held] == ["VERIFICATION_FAILED"]


@pytest.mark.parametrize(
    ("check_id", "reason"),
    [("gpu.validate.verifyx", "VERIFYX_FAILED"), ("executor.validate.disk_space", "DISK_FREE_TOO_LOW")],
)
@pytest.mark.asyncio
async def test_a_node_no_probe_has_proven_stays_held_after_a_fatal_failure_before_the_probe(
    monkeypatch, check_id, reason
) -> None:
    # never passed, or its pass revoked (a full swap to cards of the same model): keeping the stored list would lift
    # nothing on a node whose stored list is empty, so the hold is still sent
    from services.task.checks import rental_probe
    from services.task.checks.rental_probe import RentalProbeCheck

    async def held(ctx):
        return True

    monkeypatch.setattr(rental_probe, "_held_unproven", held)
    monkeypatch.setattr(rental_probe, "rental_of_this_node", lambda ctx: None)
    service = _service(pipeline_run=(False, [_event(check_id, reason)], _ctx()))
    service.pipeline_factory.build_checks.return_value = [RentalProbeCheck()]

    result = await _create_task(service)

    assert [e["what_we_saw"]["failed_reason"] for e in result.availability_errors] == ["RENTAL_PROBE_NOT_YET_PROVEN"]


@pytest.mark.asyncio
async def test_an_unread_image_never_sends_none_in_place_of_the_unproven_hold(monkeypatch) -> None:
    # gateway review at 3d8b846: the image went unread and a fatal failure ended the run before the probe on a node
    # whose pass is revoked. The image rule keeps the stored list only when nothing is sent, so the hold still goes
    from services.task.checks import rental_probe
    from services.task.checks.rental_probe import RentalProbeCheck

    async def held(ctx):
        return True

    monkeypatch.setattr(rental_probe, "_held_unproven", held)
    monkeypatch.setattr(rental_probe, "rental_of_this_node", lambda ctx: None)
    unread = _event("executor.validate.image", "OK", "info").model_copy(
        update={"what_we_saw": {EXPECTED_IMAGE_UNREAD: True}}
    )
    service = _service(pipeline_run=(False, [unread, _event("gpu.validate.verifyx", "VERIFYX_FAILED")], _ctx()))
    service.pipeline_factory.build_checks.return_value = [RentalProbeCheck()]

    result = await _create_task(service)

    assert [e["what_we_saw"]["failed_reason"] for e in result.availability_errors] == ["RENTAL_PROBE_NOT_YET_PROVEN"]
    # with no hold to send the unread image still keeps the stored list
    monkeypatch.setattr(rental_probe, "_held_unproven", AsyncMock(return_value=False))
    assert (await _create_task(service)).availability_errors is None
