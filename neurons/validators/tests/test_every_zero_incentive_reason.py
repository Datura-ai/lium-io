"""Every reason a node earns 0 is recorded, not only the first one found.

A node blocked by one rule used to hide every later rule: an 8x node with no Discord
learned about the full 8x gate only after connecting Discord. And a node whose validation
failed earned 0 with an empty reason list. Both cases now reach the backend as data.
"""
import logging
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from datura.requests.miner_requests import ExecutorSSHInfo
from incentive.config import IncentiveConfig
from incentive.default import DefaultIncentive
from incentive.miner_incentive_log import UNCLASSIFIED_VALIDATION_FAILURE, ZeroIncentiveReason
from incentive.policy import ScoringPolicy
from incentive.rental_price import RentalPriceIncentive

from core.config import settings, shared_client
from services.miner_service import MinerService
from services.task.messages import (
    ExecutorImageMessages,
    FinalizeMessages,
    TenantEnforcementMessages,
)
from services.task.models import build_msg
from services.task.score_calculator import _format_return
from services.task_service import JobResult
from tests.helpers import scoring_rates

H200 = "NVIDIA H200"
# a scrape without the NCU observation: the full 8x gate reads it as "not unrestricted"
FULL_8X_SPEC: dict = {"hard_disk": {"total": 2000 * 1024**2}, "gpu": {"details": [{"capacity": 141 * 1024}] * 8}}
# the always-enforced disk/VRAM gate fires only on this one
SHORT_DISK_SPEC: dict = {**FULL_8X_SPEC, "hard_disk": {"total": 200 * 1024**2}}


def _incentive() -> RentalPriceIncentive:
    return RentalPriceIncentive(IncentiveConfig(), scoring_rates(), {}, {}, policy=ScoringPolicy.current())


def _idle_full_8x(**overrides) -> JobResult:
    fields: dict = dict(
        executor_info=ExecutorSSHInfo(
            uuid="exec-1",
            address="10.0.0.1",
            port=8080,
            ssh_username="root",
            ssh_port=22,
            python_path="/usr/bin/python3",
            root_dir="/tmp",
            price_per_gpu=1.0,
        ),
        spec=dict(FULL_8X_SPEC),
        score=1.0,
        job_score=1.0,
        job_batch_id="2026-09-24 00:00:00",
        log_status="success",
        log_text="ok",
        gpu_model=H200,
        gpu_count=8,
        collateral_deposited=True,
        sysbox_runtime=True,
    )
    fields.update(overrides)
    return JobResult(**fields)


def _failed(**overrides) -> JobResult:
    return _idle_full_8x(
        spec=None, score=0, job_score=0, log_status="error", gpu_model=None, gpu_count=0, **overrides
    )


def _codes(result: JobResult) -> list[str]:
    return [reason.reason for reason in result.zero_incentive_reasons]


def test_full_8x_gate_is_recorded_even_when_discord_blocks(monkeypatch):

    result = _incentive().calculate_executor_score(_idle_full_8x(provider_discord_connected=False))

    # the first entry is the one the old first-match evaluation reported
    assert _codes(result) == ["provider_discord_not_connected", "flagship_without_ncu_or_split"]
    assert result.mining_score == 0
    assert result.eligible_for_rental_share is False


def test_every_hard_exclusion_and_every_enforced_gate_is_recorded_in_order(
    monkeypatch
):
    new_cfg = shared_client.config.model_copy(update={"machine_prices_p90": {H200: 0.5}})
    monkeypatch.setattr(shared_client, "_config", new_cfg)

    result = _incentive().calculate_executor_score(
        _idle_full_8x(
            provider_discord_connected=False,
            is_new_rentals_paused=True,
            is_spot=True,
            spec={**SHORT_DISK_SPEC, "ram": {"total": 16 * 1024**2}},
        )
    )

    assert _codes(result) == [
        "spot_tier",
        "provider_discord_not_connected",
        "new_rentals_paused",
        "price_above_market_p90_soft_limit",
        "insufficient_disk_for_vram",
        "insufficient_ram_for_vram",
        "flagship_without_ncu_or_split",
    ]
    assert result.mining_score == 0


def test_two_idle_pool_gates_are_both_recorded(monkeypatch):
    # price used to stop the chain: a node over the price limit never heard about its disk
    new_cfg = shared_client.config.model_copy(update={"machine_prices_p90": {H200: 0.5}})
    monkeypatch.setattr(shared_client, "_config", new_cfg)

    result = _incentive().calculate_executor_score(_idle_full_8x(gpu_count=4, spec=dict(SHORT_DISK_SPEC)))

    assert _codes(result) == ["price_above_market_p90_soft_limit", "insufficient_disk_for_vram"]
    assert result.eligible_for_rental_share is False


def _logged(caplog, reason: str) -> int:
    return sum(1 for record in caplog.records if getattr(record.msg, "extra", {}).get("reason") == reason)


# (the gate's flag or None when the gate is always enforced, the node, the reason it records when enforced, the reason its log line carries).
# The last two are the probes' "cannot measure ...; unrented incentive kept" lines: no reason, and
# the sentence is false for a node that is already excluded.
GATE_LOG_CASES = [
    (None, {}, "flagship_without_ncu_or_split", "flagship_without_ncu_or_split"),
    (None, {"gpu_count": 4, "spec": SHORT_DISK_SPEC}, "insufficient_disk_for_vram", "insufficient_disk_for_vram"),
    (
        None,
        {"gpu_count": 4, "spec": {"gpu": {"details": []}}},
        None,
        "insufficient_disk_unmeasured",
    ),
    (None, {"gpu_count": 4}, None, "power_cap_capability_unmeasured"),  # power cap gate: no flag
]


@pytest.mark.parametrize("enforced", [False, True], ids=["shadow", "enforced"])
@pytest.mark.parametrize(("flag", "node", "reason", "log_reason"), GATE_LOG_CASES, ids=lambda v: v if isinstance(v, str) else None)
def test_a_gate_logs_only_while_the_node_is_still_eligible(
    monkeypatch, caplog, enforced, flag, node, reason, log_reason
):
    # the gate lines count eligible nodes only, as before every reason was recorded; an enforced
    # gate still records its reason on the blocked node
    if flag is None and not enforced:
        pytest.skip("the gate is always enforced")
    if flag:
        monkeypatch.setattr(settings, flag, enforced)

    with caplog.at_level(logging.INFO):
        blocked = _incentive().calculate_executor_score(
            _idle_full_8x(provider_discord_connected=False, **node)
        )

    assert _logged(caplog, log_reason) == 0
    assert _codes(blocked) == ["provider_discord_not_connected"] + ([reason] if enforced and reason else [])

    # the same node, not blocked: the line is there, so the zero above is not a blind caplog
    caplog.clear()
    with caplog.at_level(logging.INFO):
        _incentive().calculate_executor_score(_idle_full_8x(**node))
    assert _logged(caplog, log_reason) == 1


def test_driver_and_sysbox_are_recorded_on_a_node_blocked_before_pricing(
    monkeypatch
):

    result = _incentive().calculate_executor_score(
        _idle_full_8x(
            gpu_count=4,
            provider_discord_connected=False,
            nvidia_driver_version="470.0.1",
            sysbox_runtime=False,
        )
    )

    assert _codes(result) == [
        "provider_discord_not_connected",
        "nvidia_driver_below_minimum",
        "sysbox_not_enabled",
    ]
    assert result.zero_incentive_reasons[1].context["driver_multiplier"] == 0.0


@pytest.mark.parametrize(
    "reported, required",
    [("580.95.05", "580.178.04"), ("595.84", "595.91.07"), ("610.43.02", "610.57.04"), ("575.57.08", "580.178.04")],
)
def test_the_driver_reason_names_the_floor_of_the_nodes_own_branch(monkeypatch, reported, required):
    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE", "on")
    result = _incentive().calculate_executor_score(
        _idle_full_8x(gpu_count=4, provider_discord_connected=False, nvidia_driver_version=reported)
    )

    driver = result.zero_incentive_reasons[_codes(result).index("nvidia_driver_below_minimum")]
    assert driver.context["required_nvidia_driver_version"] == required
    assert required in driver.message_for_miner


def test_the_driver_reason_of_a_split_remainder_names_the_network_minimum(monkeypatch):
    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE", "on")

    result = _incentive().calculate_executor_score(
        _idle_full_8x(
            gpu_count=4, provider_discord_connected=False, nvidia_driver_version="575.57.08", is_split_remainder=True
        )
    )

    driver = result.zero_incentive_reasons[_codes(result).index("nvidia_driver_below_minimum")]
    assert driver.context["required_nvidia_driver_version"] == settings.MIN_NVIDIA_DRIVER_VERSION


def test_an_eligible_node_whose_rate_collapses_on_two_factors_gets_both(monkeypatch):
    incentive = _incentive()
    job = _idle_full_8x(gpu_count=1)
    job.eligible_for_rental_share = True
    job.hourly_rate = 5.0
    job.sysbox_multiplier = 0.0
    job.sysbox_runtime = False
    job.driver_multiplier = 0.0
    job.count_bucket = 1
    job.max_cap = 0

    incentive._post_process_job_result("hk", job)

    assert _codes(job) == [
        "no_unrented_capacity_for_gpu_count",
        "nvidia_driver_below_minimum",
        "sysbox_not_enabled",
    ]


def test_a_healthy_idle_node_has_no_reason():
    result = _incentive().calculate_executor_score(_idle_full_8x(gpu_count=4, spec=None))

    assert result.zero_incentive_reasons == []
    assert result.eligible_for_rental_share is True


# ── a zero caused by a failed validation carries the failing check's code ─────


def _failed_check_event(reason: str, check_id: str) -> object:
    return build_msg(
        event="Recommended image is not cached on the executor",
        reason=reason,
        severity="error",
        impact="Validation failed",
        remediation="Pull the recommended image on the host.",
        check_id=check_id,
    )


@pytest.mark.parametrize("engine", [RentalPriceIncentive, DefaultIncentive])
def test_failed_validation_zero_carries_the_check_reason_code(engine):
    event = _failed_check_event("RECOMMENDED_IMAGE_NOT_CACHED", "recommended_image")
    result = _failed(validation_event=event, failure_reason_code="RECOMMENDED_IMAGE_NOT_CACHED")
    incentive = engine(IncentiveConfig(), scoring_rates(), {"hk": [result]}, {}, policy=ScoringPolicy.current())

    incentive._pre_process_job_result("hk", result)

    assert _codes(result) == [ZeroIncentiveReason.VALIDATION_FAILED]
    context = result.zero_incentive_reasons[0].context
    assert context["reason_code"] == "RECOMMENDED_IMAGE_NOT_CACHED"
    assert context["check_id"] == "recommended_image"
    assert context["remediation"] == "Pull the recommended image on the host."
    assert "RECOMMENDED_IMAGE_NOT_CACHED" in result.zero_incentive_reasons[0].message_for_miner


def test_failed_validation_code_comes_from_the_run_not_a_later_event():
    # the check that ended the run wins; an unrelated event's check_id is not borrowed
    event = _failed_check_event("SOMETHING_ELSE", "other_check")
    result = _failed(validation_event=event, failure_reason_code="VERIFYX_FAILED_GPU_MISMATCH")

    _incentive()._pre_process_job_result("hk", result)

    context = result.zero_incentive_reasons[0].context
    assert context["reason_code"] == "VERIFYX_FAILED_GPU_MISMATCH"
    assert context["check_id"] is None


def test_failed_validation_without_any_code_is_never_empty():
    # an exception in the pipeline produces no event and no code
    result = _failed()

    _incentive()._pre_process_job_result("hk", result)

    assert _codes(result) == [ZeroIncentiveReason.VALIDATION_FAILED]
    assert result.zero_incentive_reasons[0].context["reason_code"] == UNCLASSIFIED_VALIDATION_FAILURE


@pytest.mark.asyncio
async def test_a_full_cycle_publishes_the_failed_node_reason_once(monkeypatch):
    failed = _failed(failure_reason_code="RECOMMENDED_IMAGE_NOT_CACHED")
    healthy = _idle_full_8x(
        gpu_count=4, spec=None, executor_info=failed.executor_info.model_copy(update={"uuid": "exec-2"})
    )
    incentive = RentalPriceIncentive(
        IncentiveConfig(),
        scoring_rates({H200: 0.3}, tao_price=300.0, alpha_rate=0.001),
        {"hk": [failed, healthy]},
        {H200: 4},
        policy=ScoringPolicy.current(),
    )

    incentive.calculate_mining_scores()
    failed.scored_at = datetime.now(UTC)
    redis_service = MagicMock(publish=AsyncMock())
    service = MinerService(
        ssh_service=MagicMock(), task_service=MagicMock(), redis_service=redis_service, attestation_service=MagicMock()
    )
    await service.spec_publisher.publish_machine_specs([failed], miner_hotkey="hk", miner_coldkey="ck")

    _, payload = redis_service.publish.await_args.args
    assert [reason["reason"] for reason in payload["incentive_reasons"]] == ["validation_failed"]
    assert payload["incentive_reasons"][0]["context"]["reason_code"] == "RECOMMENDED_IMAGE_NOT_CACHED"
    assert payload["incentive"] == 0.0


# ── a run that passed every check but scored 0 is not a failed check ─────────


def _passed_but_zero(event_reason: str, remediation: str, **overrides) -> JobResult:
    # the score gate zeroed a run whose checks all passed: failure_reason_code is the code of the
    # event that ended it, the finalize event or the rented halt (services/task/service.py)
    event = build_msg(
        event="Validation task completed",
        reason=event_reason,
        severity="warning",
        impact="Job score=0, actual score=0",
        remediation=remediation,
        check_id="pipeline.finalize",
    )
    return _idle_full_8x(
        score=0, job_score=0, log_status="warning", validation_event=event, failure_reason_code=event_reason, **overrides
    )


PASSED_BUT_ZERO = [
    (FinalizeMessages.COMPLETED.reason, "Address issues: WARNING: Collateral required but not deposited", {}),
    (TenantEnforcementMessages.ALREADY_RENTED.reason, "No action needed.", {"is_rented": True}),
]


@pytest.mark.parametrize("engine", [RentalPriceIncentive, DefaultIncentive])
@pytest.mark.parametrize(("event_reason", "remediation", "overrides"), PASSED_BUT_ZERO, ids=["finalize", "rented"])
def test_a_run_that_passed_every_check_gets_no_validation_failed(engine, event_reason, remediation, overrides):
    result = _passed_but_zero(event_reason, remediation, **overrides)
    incentive = engine(IncentiveConfig(), scoring_rates(), {"hk": [result]}, {}, policy=ScoringPolicy.current())

    incentive._pre_process_job_result("hk", result)

    # no "fix the failed check" for a node that failed none; nothing new is recorded for it
    assert _codes(result) == []


@pytest.mark.parametrize("engine", [RentalPriceIncentive, DefaultIncentive])
def test_a_rented_node_zeroed_by_a_non_fatal_check_says_why(engine):
    slow = "A rented pod gets far too little network or disk throughput (network: pypi 2.1 Mbps, 10 Mbps required)"
    # the calculator's own output: a rented node keeps job_score 1 while its pay score is 0
    score, job_score, warning = _format_return(0.0, 0.0, [slow, "A GPU is not the model the node reports"], True)
    event = build_msg(
        event="Executor already rented",
        reason=TenantEnforcementMessages.ALREADY_RENTED.reason,
        severity="info",
        impact=f"Reported rented score={job_score} (actual={score})",
        remediation=f"No action needed.{warning}",
    )
    result = _idle_full_8x(
        score=score, job_score=job_score, is_rented=True, validation_event=event, failure_reason_code=event.reason_code
    )
    incentive = engine(IncentiveConfig(), scoring_rates(), {"hk": [result]}, {}, policy=ScoringPolicy.current())

    incentive._pre_process_job_result("hk", result)

    assert result.mining_score == 0
    assert _codes(result) == [ZeroIncentiveReason.RENTED_SCORE_ZEROED]
    reason = result.zero_incentive_reasons[0]
    assert reason.message_for_miner == (
        "No subnet incentive while rented: A rented pod gets far too little network or disk throughput; "
        "A GPU is not the model the node reports. Open the node in the portal for the fix."
    )
    assert reason.context["detail"].startswith(slow)


@pytest.mark.parametrize("engine", [RentalPriceIncentive, DefaultIncentive])
@pytest.mark.parametrize(
    ("failure_reason_code", "overrides"),
    [(ExecutorImageMessages.OUTDATED.reason, {})],
    ids=["image-check-failed"],
)
def test_an_outdated_image_is_one_reason_for_one_cause(engine, failure_reason_code, overrides):
    result = _idle_full_8x(
        score=0,
        job_score=0,
        log_status="error",
        failure_reason_code=failure_reason_code,
        executor_image_report={"status": "OUTDATED", "expected_ref": "daturaai/compute-subnet-executor:latest"},
        **overrides,
    )
    incentive = engine(IncentiveConfig(), scoring_rates(), {"hk": [result]}, {}, policy=ScoringPolicy.current())

    incentive._pre_process_job_result("hk", result)

    assert _codes(result) == ["outdated_executor_image"]


@pytest.mark.parametrize("engine", [RentalPriceIncentive, DefaultIncentive])
def test_an_unofficial_image_is_one_reason_for_one_cause(engine):
    result = _idle_full_8x(
        score=0,
        job_score=0,
        log_status="error",
        failure_reason_code=ExecutorImageMessages.UNOFFICIAL.reason,
        executor_image_report={"status": "UNOFFICIAL", "expected_ref": "daturaai/compute-subnet-executor:latest"},
    )
    incentive = engine(IncentiveConfig(), scoring_rates(), {"hk": [result]}, {}, policy=ScoringPolicy.current())

    incentive._pre_process_job_result("hk", result)

    assert _codes(result) == ["outdated_executor_image"]


# ── excluded nodes: scored 0, never an exception ──────────────────────────────


@pytest.mark.parametrize("exclusion", [{"is_spot": True}, {"is_provider_banned": True}], ids=["spot", "banned"])
def test_a_rented_excluded_node_scores_zero(exclusion):
    rented_healthy = _idle_full_8x(gpu_count=4, spec=None, is_rented=True)
    incentive = RentalPriceIncentive(
        IncentiveConfig(),
        scoring_rates({H200: 0.3}),
        {"hk": [rented_healthy]},
        {H200: 4},
        policy=ScoringPolicy.current(),
    )
    assert incentive.calculate_executor_score(rented_healthy).mining_score > 0

    result = incentive.calculate_executor_score(
        _idle_full_8x(gpu_count=4, spec=None, is_rented=True, **exclusion)
    )

    assert result.mining_score == 0
    assert result.eligible_for_rental_share is False
    assert len(_codes(result)) == 1


def test_an_excluded_node_with_a_model_the_validator_does_not_know_scores_zero():
    # get_base_model_for_gpu raises on an unknown model; the exclusion is its reason, not a crash
    result = _incentive().calculate_executor_score(_idle_full_8x(gpu_model="NVIDIA FAKE 9000", is_spot=True))

    assert _codes(result) == ["spot_tier"]
    assert result.mining_score == 0
    assert result.eligible_for_rental_share is False


# ── a rented node whose mining score is zeroed for no Sysbox ─────────


def _rented(rental_created_at: datetime = datetime(2030, 1, 1), **overrides) -> JobResult:
    return _idle_full_8x(
        gpu_count=4, spec=None, is_rented=True, rental_created_at=rental_created_at, **overrides
    )


def _score_one_cycle(result: JobResult) -> JobResult:
    incentive = RentalPriceIncentive(
        IncentiveConfig(),
        scoring_rates({H200: 0.3}, tao_price=300.0, alpha_rate=0.001),
        {"hk": [result]},
        {H200: 4},
        policy=ScoringPolicy.current(),
    )
    incentive.calculate_mining_scores()
    return result


def test_a_rented_node_without_confirmed_sysbox_names_the_reason(monkeypatch):
    rented = _rented(sysbox_runtime=False)

    result = _score_one_cycle(rented)

    assert _codes(result) == [ZeroIncentiveReason.RENTED_SYSBOX_NOT_CONFIRMED]
    assert result.sysbox_multiplier == 0
    assert result.incentive == 0
    message = result.zero_incentive_reasons[0].message_for_miner
    assert message.startswith("Rented node")
    # a restic job has a named helper container, a tar job only its script: the reboot advice waits for both
    assert "name=lium-storage-" in message and "(backup|restore)_storage[.]py" in message


def test_a_rental_older_than_april_2026_without_sysbox_also_scores_zero():
    # the old rule only cut 20% from a rental created before 3 Apr 2026; sysbox is now required for every rental
    result = _score_one_cycle(_rented(rental_created_at=datetime(2026, 1, 1), sysbox_runtime=False))

    assert _codes(result) == [ZeroIncentiveReason.RENTED_SYSBOX_NOT_CONFIRMED]
    assert result.sysbox_multiplier == 0
    assert result.mining_score == 0


def test_a_rented_node_with_confirmed_sysbox_has_no_reason(monkeypatch):
    rented = _rented(sysbox_runtime=True)

    result = _score_one_cycle(rented)

    assert _codes(result) == []
    assert result.mining_score > 0


def test_an_idle_node_without_sysbox_keeps_only_the_idle_reason(monkeypatch):
    idle = _idle_full_8x(gpu_count=4, spec=None, sysbox_runtime=False)

    result = _score_one_cycle(idle)

    # unchanged: the idle reasons only, never the rented one
    assert _codes(result) == ["no_unrented_capacity_for_gpu_count", "sysbox_not_enabled"]


@pytest.mark.parametrize("is_rented", [False, True])
def test_a_node_in_a_maintenance_window_earns_nothing_rented_or_not(is_rented):
    result = _incentive().calculate_executor_score(
        _idle_full_8x(gpu_count=4, is_rented=is_rented, is_in_maintenance=True)
    )

    assert _codes(result)[0] == "provider_maintenance"
    assert result.mining_score == 0
    assert result.eligible_for_rental_share is False


# ── the backend reports a problem on a filler entry (DAH-7419) ───────────────


@pytest.mark.parametrize(
    "tier", [{}, {"is_spot": True, "is_on_spot_pay_list": True}], ids=["secure", "spot"]
)
def test_an_unrented_node_with_a_reported_filler_problem_gets_no_unrented_incentive(tier):
    result = _incentive().calculate_executor_score(
        _idle_full_8x(gpu_count=4, is_filler_low_output=True, **tier)
    )

    assert _codes(result) == ["filler_low_output"]
    assert result.zero_incentive_reasons[0].message_for_miner.startswith("Pearl output far below normal")
    assert result.mining_score == 0
    assert result.eligible_for_rental_share is False


@pytest.mark.parametrize(
    "tier", [{}, {"is_spot": True, "is_on_spot_pay_list": True}], ids=["secure", "spot"]
)
def test_an_unrented_node_without_a_reported_filler_problem_keeps_its_unrented_incentive(tier):
    result = _incentive().calculate_executor_score(_idle_full_8x(gpu_count=4, **tier))

    assert "filler_low_output" not in _codes(result)


def test_a_rented_node_with_a_reported_filler_problem_is_paid_as_before():
    flagged = _score_one_cycle(_rented(sysbox_runtime=True, is_filler_low_output=True))
    unflagged = _score_one_cycle(_rented(sysbox_runtime=True))

    assert _codes(flagged) == []
    assert flagged.mining_score == unflagged.mining_score > 0


def _score_partly_rented(monkeypatch, **overrides) -> JobResult:
    # 8 GPUs, 2 rented: scored as a rented and a free portion, merged back into one result
    result = _idle_full_8x(
        gpu_count=8,
        spec=None,
        is_rented=True,
        rented_gpu_count=2,
        supports_gpu_splitting=True,
        gpu_splitting_min_count=1,
        rental_created_at=datetime(2030, 1, 1),
        **overrides,
    )
    incentive = RentalPriceIncentive(
        IncentiveConfig(),
        scoring_rates({H200: 0.3}),
        {"hk": [result]},
        {H200: 8},
        policy=ScoringPolicy.current(),
    )
    monkeypatch.setattr(incentive, "_calculate_rental_share", Mock(return_value=0.1))
    incentive.calculate_mining_scores()
    return result


def test_a_partly_rented_node_with_a_reported_filler_problem_loses_only_the_free_part(monkeypatch):
    flagged = _score_partly_rented(monkeypatch, is_filler_low_output=True)
    unflagged = _score_partly_rented(monkeypatch)

    assert unflagged.incentive_idle > 0
    assert flagged.incentive_idle == 0
    assert unflagged.incentive_rented > 0
    assert flagged.incentive_rented == pytest.approx(unflagged.incentive_rented)
    assert flagged.mining_score == pytest.approx(unflagged.mining_score)
    assert _codes(flagged) == ["filler_low_output"]
    assert flagged.gpu_count == 8
