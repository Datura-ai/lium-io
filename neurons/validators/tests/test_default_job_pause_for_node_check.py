"""DAH-9162: the validator asks the backend to pause Default Job, and reads the next run on idle cards."""

import logging
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from protocol.vc_protocol.compute_requests import (
    DefaultJobPauseResponse,
    RentedExecutor,
    RentedExecutorsResponse,
    RentedPod,
)
from services.matrix_validation_service import UUID_MISMATCH_ERROR_PREFIX, AllCardsProbe, ValidationResult
from services.redis_service import RENTAL_PROBE_FAILED_PREFIX, RENTAL_PROBE_OK_PREFIX
from services.task.checks import capability, rental_probe
from services.task.checks.capability import CapabilityCheck

from tests.helpers import build_services, build_state, default_executor

NODE = "executor-123"
ASKED_KEY = f"default_job_pause_asked:miner-hotkey:{NODE}"
PROBE_PASS_KEY = f"{RENTAL_PROBE_OK_PREFIX}:{NODE}"
SPECS = {
    "gpu": {"count": 2, "details": [{"name": "NVIDIA GeForce RTX 4090", "uuid": f"GPU-{i}"} for i in range(2)]},
    "boot_id": "boot-1",
}


class _Validation:
    def __init__(self, card_reasons=("", ""), card_metrics=None):
        self.card_reasons = card_reasons
        self.card_metrics = card_metrics

    async def validate_gpu_model_and_process_job(self, **_):
        failed = [f"card {i}: {reason}" for i, reason in enumerate(self.card_reasons) if reason]
        return ValidationResult(
            success=True,
            card_metrics=self.card_metrics,
            all_cards=AllCardsProbe(
                passed=not failed,
                failure_reason="; ".join(failed),
                elapsed_seconds=1.0,
                over_wall_clock=False,
                per_card=[
                    {"card_index": i, "ok": not reason, "reason": reason} for i, reason in enumerate(self.card_reasons)
                ],
            ),
        )


@pytest.fixture(autouse=True)
def _every_node_is_a_canary(monkeypatch):
    monkeypatch.setattr(capability, "DEFAULT_JOB_PAUSE_CANARY_PERCENT", 100)
    monkeypatch.setattr(capability.settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", False)
    monkeypatch.setattr(capability.settings, "FILLER_MATMUL_SAMPLE_EVERY_N_CYCLES", 0)
    # only card 0's missing numbers are read; they are not under test
    monkeypatch.setattr(capability, "unmeasured_cards", lambda *_a, **_kw: set())


@pytest.fixture
def services():
    node_services = build_services(validation=_Validation())
    node_services.redis.store[PROBE_PASS_KEY] = "1764230400"
    node_services.backend.pause_default_job.return_value = DefaultJobPauseResponse(paused=True)
    return node_services


def _held_by_default_job(owner="lium", pods=()) -> RentedExecutorsResponse:
    rented = RentedExecutor(
        miner_hotkey="miner-hotkey", executor_ip_address="127.0.0.1", executor_ip_port="22", pods=list(pods)
    )
    return RentedExecutorsResponse(
        executors={NODE: rented} if pods else {},
        filler_containers_by_executor={NODE: "filler_active"},
        all_filler_containers_by_executor={NODE: ["filler_active"]},
        default_job_owner_by_executor={NODE: owner},
    )


def _pass_of(context_factory, services, *, rented_data=None, specs=SPECS, gpu_uuids="GPU-0,GPU-1"):
    state = build_state(specs=specs, gpu_uuids=gpu_uuids, rented_data=rented_data)
    return CapabilityCheck().run(context_factory(services=services, state=state))


@pytest.mark.asyncio
async def test_a_due_node_is_asked_once_a_day_and_its_pass_is_unchanged(context_factory, services):
    first = await _pass_of(context_factory, services, rented_data=_held_by_default_job())
    second = await _pass_of(context_factory, services, rented_data=_held_by_default_job())

    services.backend.pause_default_job.assert_awaited_once_with(miner_hotkey="miner-hotkey", executor_uuid=NODE)
    assert services.redis.ttl[ASKED_KEY] == 24 * 60 * 60
    assert first.passed and second.passed
    assert first.event.what_we_saw == second.event.what_we_saw == {"filler_container": "filler_active"}


@pytest.mark.asyncio
async def test_a_rented_node_is_never_asked(context_factory, services):
    pod = RentedPod(pod_id="pod-1", container_name="pod_p1", gpu_uuids=["GPU-0"])

    await _pass_of(context_factory, services, rented_data=_held_by_default_job(pods=[pod]))

    services.backend.pause_default_job.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_providers_own_job_is_never_asked(context_factory, services):
    await _pass_of(context_factory, services, rented_data=_held_by_default_job(owner="miner"))

    services.backend.pause_default_job.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_single_card_node_is_never_asked(context_factory, services):
    await _pass_of(context_factory, services, rented_data=_held_by_default_job(), specs={"gpu": {"count": 1}})

    services.backend.pause_default_job.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_node_outside_the_canaries_is_never_asked(context_factory, services, monkeypatch):
    monkeypatch.setattr(capability, "DEFAULT_JOB_PAUSE_CANARY_PERCENT", 0)

    await _pass_of(context_factory, services, rented_data=_held_by_default_job())

    services.backend.pause_default_job.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_node_with_a_failed_rental_probe_is_not_asked(context_factory, services):
    services.redis.store[f"{RENTAL_PROBE_FAILED_PREFIX}:{NODE}"] = "create:"

    await _pass_of(context_factory, services, rented_data=_held_by_default_job())

    services.backend.pause_default_job.assert_not_awaited()


@pytest.mark.asyncio
async def test_enforcement_stops_the_filler_its_own_way(context_factory, services, monkeypatch):
    monkeypatch.setattr(capability.settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", True)

    await _pass_of(context_factory, services, rented_data=_held_by_default_job())

    services.backend.pause_default_job.assert_not_awaited()


@pytest.mark.asyncio
async def test_no_ask_when_the_daily_mark_cannot_be_written(context_factory, services):
    services.redis.fail_next_set_of.add(ASKED_KEY)

    result = await _pass_of(context_factory, services, rented_data=_held_by_default_job())

    services.backend.pause_default_job.assert_not_awaited()
    assert result.passed


@pytest.mark.asyncio
async def test_no_answer_from_the_backend_leaves_the_pass_alone(context_factory, services):
    services.backend.pause_default_job.return_value = None

    result = await _pass_of(context_factory, services, rented_data=_held_by_default_job())

    assert result.passed


@pytest.mark.asyncio
@pytest.mark.parametrize("card_reasons", [("", ""), ("", "wrong_answer")], ids=["passed", "failed"])
async def test_a_node_whose_cards_gave_a_verdict_today_is_not_asked(context_factory, services, card_reasons):
    services.validation.card_reasons = card_reasons
    await _pass_of(context_factory, services)

    await _pass_of(context_factory, services, rented_data=_held_by_default_job())

    services.backend.pause_default_job.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changed", [{"gpu_uuids": "GPU-0,GPU-9"}, {"specs": {**SPECS, "boot_id": "boot-2"}}], ids=["other_card", "reboot"]
)
async def test_other_cards_or_a_reboot_make_the_node_due_again(context_factory, services, changed):
    await _pass_of(context_factory, services)

    await _pass_of(context_factory, services, rented_data=_held_by_default_job(), **changed)

    services.backend.pause_default_job.assert_awaited_once_with(miner_hotkey="miner-hotkey", executor_uuid=NODE)


@pytest.mark.asyncio
async def test_the_all_cards_run_after_a_pause_changes_nothing_but_the_log(context_factory, services, caplog):
    await _pass_of(context_factory, services, rented_data=_held_by_default_job())
    services.validation.card_reasons = ("", "no_answer")
    # an RTX 3060's numbers on card 1, listed as an RTX 4090
    services.validation.card_metrics = {1: {"cc": "8.6", "sm_count": 28}}

    with caplog.at_level(logging.INFO):
        result = await _pass_of(context_factory, services)

    assert result.passed and result.updates.get("gpu_model_passed") is None
    assert services.redis.store[PROBE_PASS_KEY] == "1764230400"
    verdict = next(record.msg.extra for record in caplog.records if "All-cards verdict" in record.getMessage())
    assert (verdict["outcome"], verdict["card_refused"]) == ("failed", True)
    assert [mismatch["card_index"] for mismatch in verdict["gpu_model_mismatches"]] == [1]
    assert verdict["after_default_job_pause"] is True


@pytest.mark.asyncio
async def test_an_unreadable_pause_mark_keeps_the_run_log_only(context_factory, services):
    services.redis.store[ASKED_KEY] = "not a time"
    services.validation.card_reasons = ("", "no_answer")

    result = await _pass_of(context_factory, services)

    assert result.passed
    assert services.redis.store[PROBE_PASS_KEY] == "1764230400"


@pytest.mark.asyncio
async def test_a_card_that_waits_for_its_own_full_check_is_not_preceded_by_a_pause(
    context_factory, services, monkeypatch
):
    monkeypatch.setattr(capability.settings, "FILLER_MATMUL_SAMPLE_EVERY_N_CYCLES", 96)
    no_answer = ValidationResult(
        success=False,
        error_message=f"{UUID_MISMATCH_ERROR_PREFIX}: expected 'x', got 'None'",
        returned_uuid="None",
        stderr="no CUDA-capable device is detected",
    )
    services.validation.validate_gpu_model_and_process_job = AsyncMock(return_value=no_answer)

    result = await _pass_of(context_factory, services, rented_data=_held_by_default_job())

    assert result.passed
    assert f"gpu_model_full_check_due:miner-hotkey:{NODE}" in services.redis.store
    services.backend.pause_default_job.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_same_run_without_a_pause_still_judges_every_card(context_factory, services):
    services.validation.card_reasons = ("", "no_answer")
    services.validation.card_metrics = {1: {"cc": "8.6", "sm_count": 28}}

    result = await _pass_of(context_factory, services)

    assert not result.passed


@pytest.mark.asyncio
async def test_a_refused_card_drops_the_probe_pass_again_once_the_pause_is_over(context_factory, services):
    services.redis.store[ASKED_KEY] = "1764230400"
    services.validation.card_reasons = ("", "no_answer")

    await _pass_of(context_factory, services)

    assert services.redis.store[PROBE_PASS_KEY] == rental_probe._PASS_REVOKED_VALUE


def test_about_a_tenth_of_the_nodes_are_canaries_and_they_stay_the_same(context_factory, monkeypatch):
    monkeypatch.setattr(capability, "DEFAULT_JOB_PAUSE_CANARY_PERCENT", 10)
    contexts = [
        context_factory(executor=default_executor().model_copy(update={"uuid": str(uuid4())})) for _ in range(3000)
    ]

    first = [capability._is_default_job_pause_canary(ctx) for ctx in contexts]
    second = [capability._is_default_job_pause_canary(ctx) for ctx in contexts]

    assert first == second
    assert 0.07 < sum(first) / len(first) < 0.13
