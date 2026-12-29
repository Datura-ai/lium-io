import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID

import pytest

from clients.compute_client import ComputeClient
from core.config import settings
from core.wave_publisher import FAILED_MINER_EXECUTOR_UUID, WavePublisher
from incentive.policy import ScoringPolicy
from incentive.rates import ScoringRates
from incentive.scoring import ScoringInputs, calculate_incentive, prepare_mining_scores
from protocol.vc_protocol.validator_requests import ExecutorSpecRequest, PodContainerState, PodSshObservation, PodStatesReport
from services.machine_spec_publisher import MachineSpecPublisher
from services.redis_service import MACHINE_SPEC_CHANNEL, POD_STATES_CHANNEL
from tests.test_incentive_flow import _run_sync_with_jobs
from tests.test_spot_node_pay import H100, _config, _node, _spot

pytest_plugins = ["fixtures.incentive_fixtures"]

SCORED_AT = datetime(2026, 9, 28, 0, 5, tzinfo=UTC)
MINER = "synthetic-miner"
COLDKEY = "synthetic-owner"


def _publisher(monkeypatch):
    monkeypatch.setattr(settings, "DRY_RUN", False)
    monkeypatch.setattr(settings, "BITTENSOR_NETUID", 51)
    monkeypatch.setattr(settings, "SCORING_EXCLUDED_HOTKEYS", "excluded")
    monkeypatch.setattr(settings, "IDLE_INCENTIVE_EXCLUDED_HOTKEYS", "")
    monkeypatch.setattr("services.machine_spec_publisher.time", SimpleNamespace(time=SCORED_AT.timestamp))
    service = MachineSpecPublisher(AsyncMock())
    service.redis_service.publish.return_value = 1
    return service


async def _queued_specs(service, messages):
    async def listen():
        for message in messages:
            yield {"channel": MACHINE_SPEC_CHANNEL.encode(), "data": json.dumps(message).encode()}
        raise asyncio.CancelledError

    service.redis_service.subscribe.return_value = SimpleNamespace(listen=listen, aclose=AsyncMock())
    client = ComputeClient.__new__(ComputeClient)
    client.container_service = service
    client.my_hotkey = lambda: "synthetic-validator"
    client.logging_extra = {}
    client.lock = asyncio.Lock()
    client.message_queue = []
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(client.subscribe_mesages_from_redis(), timeout=2)
    service.redis_service.subscribe.assert_awaited_once()
    assert MACHINE_SPEC_CHANNEL in service.redis_service.subscribe.await_args.args
    assert all(isinstance(spec, ExecutorSpecRequest) for spec in client.message_queue)
    return [spec.model_dump(mode="json") for spec in client.message_queue]


def _spec():
    return {
        "gpu": {"count": 8, "details": []},
        "cpu": {"model": "synthetic", "count": 16},
        "ram": {"total": 128, "used": 64, "free": 64},
    }


def _machine(index, **fields):
    return _node(str(UUID(int=index)), spec=_spec(), **fields)


def _scoring_inputs(rows, price=500.0):
    config = _config(cap=256)
    config.max_unrented_gpus["H100"][1] = 256
    return ScoringInputs(
        config=config,
        policy=ScoringPolicy.current(),
        rates=ScoringRates(
            gpu_portions={H100: 0.3}, uptime_minutes={}, tao_price=price, alpha_rate=0.5,
            miner_pool_ratio=0.5, referral_weights={},
        ),
        miners=[],
        results_by_hotkey=rows,
        total_gpu_model_count_map={H100: 64},
    )


def _score(rows, price=500.0):
    inputs = _scoring_inputs(rows, price)
    before = inputs.model_dump_json()
    scored = calculate_incentive(inputs)
    publication = scored.publication_results(None if scored.price_missing else SCORED_AT)
    assert inputs.model_dump_json() == before
    return publication


async def _publish_examples(service):
    split = dict(is_rented=True, supports_gpu_splitting=True, gpu_splitting_min_count=1, rented_gpu_count=2)
    rows = {
        "rented": _machine(1, is_rented=True, availability_errors=[], ssh_pub_keys=[]),
        "idle": _machine(2),
        "spot": _spot(str(UUID(int=3)), spec=_spec(), filler_revenue_per_gpu_hour=2.0),
        "zero": _machine(4, is_in_maintenance=True, is_new_rentals_paused=True),
        "mixed": _machine(5, **split),
        "mixed_zero_idle": _machine(6, **split, is_new_rentals_paused=True),
        "flex": _machine(7, is_flex=True, has_lium_filler=True, filler_revenue_per_gpu_hour_at_spot_sample=3.0),
        "floor": _machine(8, filler_revenue_per_gpu_hour=14.0),
        "outdated": _machine(9, executor_image_report={"status": "OUTDATED", "expected_ref": "example:v2"}),
        "failed": _machine(10, score=0, job_score=0, log_status="error"),
    }
    scoring_excluded_node = _machine(11)
    publication = _score({MINER: list(rows.values()), "excluded": [scoring_excluded_node]})
    await service.publish_machine_specs(publication[MINER], MINER, COLDKEY)
    await service.publish_machine_specs(publication["excluded"], "excluded", COLDKEY)
    no_price = _machine(12)
    unpriced = _score({MINER: [no_price]}, price=None)
    await service.publish_machine_specs(unpriced[MINER], MINER, COLDKEY)
    early_unreachable_node = _machine(13, score=0, job_score=0, availability_errors=[{"reason_code": "EXECUTOR_UNREACHABLE_BY_MINER"}])
    ssh_only_node = _node(str(UUID(int=14)), score=0, job_score=0, gpu_count=0, gpu_model=None,
                pod_ssh=[PodSshObservation(pod_id=str(UUID(int=15)), result="timeout", observed_at=SCORED_AT.replace(minute=1))])
    placeholder = _node(FAILED_MINER_EXECUTOR_UUID, score=0, job_score=0, gpu_count=0, gpu_model=None)
    await service.publish_machine_specs([early_unreachable_node], MINER, COLDKEY, is_whole_miner_batch=False, published_early=True)
    await service.publish_machine_specs([ssh_only_node], MINER, COLDKEY, is_whole_miner_batch=False)
    await service.publish_machine_specs([placeholder], MINER, COLDKEY)
    return [*rows, "excluded", "missing_price", "early", "ssh_only", "placeholder"]


@pytest.mark.asyncio
async def test_redis_and_queued_specs_match_the_synthetic_cycle(monkeypatch):
    # Baseline 0963cc8bc33d9f6cd6ad3c6b323f81e22c21430f, excluding only the retired task_id
    # and coro_name from incentive log lines. No other log fields are normalized.
    service = _publisher(monkeypatch)
    fixture = json.loads((Path(__file__).parent / "fixtures/incentive_publication.json").read_text())

    cases = await _publish_examples(service)
    messages = [call.args for call in service.redis_service.publish.await_args_list]

    assert cases == list(fixture["cases"])
    expected = [fixture["common"] | fields for fields in fixture["cases"].values()]
    assert messages == [(MACHINE_SPEC_CHANNEL, message) for message in expected]
    requests = await _queued_specs(service, [message for _, message in messages])
    assert requests == [
        {
            **message,
            "scored_at": "2026-09-28T00:05:00Z" if message["scored_at"] else None,
            "validator_hotkey": "synthetic-validator",
            "message_type": "ExecutorSpecRequest",
            "forwarded_at": None,
            "queue_depth": None,
        }
        for message in expected
    ]


def _cycle_rows(service):
    first = _machine(1)
    reset = _machine(2, carried_for_renter_gpu_reset=True)
    changed = _machine(3, carried_for_rental_change=True)
    duplicate = _machine(1, duplicate_shares_kept_row=True, score=0, job_score=0)
    stale = _machine(4, failure_reason_code="EXECUTOR_UNREACHABLE_BY_MINER", observed_at=1.0)
    service.express_published[stale.executor_info.uuid] = stale.job_batch_id
    service.express_published_miner[stale.executor_info.uuid] = MINER
    service.express_passed_at[stale.executor_info.uuid] = 2.0
    last = _machine(5)
    placeholder = _node(FAILED_MINER_EXECUTOR_UUID, score=0, job_score=0, gpu_count=0, gpu_model=None)
    return first, reset, changed, duplicate, stale, last, placeholder


@pytest.mark.asyncio
async def test_cycle_records_handled_ids_and_counts_only_visible_rows_in_the_published_batch(
    monkeypatch, validator_with_mocks, create_neuron_info, caplog
):
    validator = validator_with_mocks
    validator.redis_service.hgetall.return_value = {}
    service = _publisher(monkeypatch)
    validator.miner_service.spec_publisher.publish_machine_specs = AsyncMock(wraps=service.publish_machine_specs)
    validator.miner_service.spec_publisher.publish_pod_states = AsyncMock(wraps=service.publish_pod_states)
    first, reset, changed, duplicate, stale, last, placeholder = _cycle_rows(service)
    rows = [first, reset, changed, duplicate, stale, last, placeholder]
    inputs = _scoring_inputs({MINER: rows})
    before = inputs.model_dump_json()
    validator.prepare_scoring = AsyncMock(return_value=(inputs, prepare_mining_scores(inputs)))
    validator.publish_gpu_estimates = AsyncMock()
    miner = create_neuron_info(2, MINER, COLDKEY)

    with caplog.at_level("INFO"):
        await _run_sync_with_jobs(validator, [miner], {}, job_batch_id=first.job_batch_id)

    assert caplog.messages.count("[sync] All Jobs finished") == 1
    assert inputs.model_dump_json() == before
    validator.redis_service.mark_executors_validated.assert_awaited_once_with(
        [row.executor_info.uuid for row in [first, reset, changed, duplicate, stale, last]]
    )
    messages = [call.args[1] for call in service.redis_service.publish.await_args_list]
    assert [(row["executor_uuid"], row["batch_total"]) for row in messages] == [
        (first.executor_info.uuid, 3),
        (last.executor_info.uuid, 3),
        (FAILED_MINER_EXECUTOR_UUID, 3),
    ]


@pytest.mark.asyncio
async def test_only_visible_rows_count_towards_the_batch_but_carried_nodes_keep_their_credit(monkeypatch):
    service = _publisher(monkeypatch)
    publisher = WavePublisher(service, {})
    first, reset, changed, duplicate, stale, last, placeholder = _cycle_rows(service)
    jobs = {MINER: [first, reset, changed, duplicate, stale, last, placeholder]}
    publication = _score(jobs)

    handled = await publisher.publish_cycle_specs(publication, {MINER: COLDKEY})

    assert reset.incentive is changed.incentive is None
    assert publication[MINER][1].incentive > 0 and publication[MINER][2].incentive > 0
    assert handled == [row.executor_info.uuid for row in [first, reset, changed, duplicate, stale, last]]
    messages = [call.args[1] for call in service.redis_service.publish.await_args_list]
    assert [(row["executor_uuid"], row["batch_total"]) for row in messages] == [
        (first.executor_info.uuid, 3),
        (last.executor_info.uuid, 3),
        (FAILED_MINER_EXECUTOR_UUID, 3),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("receivers", [ConnectionError("offline"), 0, 1])
@pytest.mark.parametrize("container_state", ["running", "absent"])
async def test_pod_follow_up_and_availability_follow_the_publish_outcome(monkeypatch, receivers, container_state):
    service = _publisher(monkeypatch)
    rental_id = str(UUID(int=21)) if container_state == "absent" else None
    state = PodContainerState(
        pod_id=str(UUID(int=20)), container_state=container_state, observed_at=SCORED_AT, cleanup_rental_id=rental_id
    )
    node = _machine(1, pod_states=[state], availability_errors=[])
    other = _machine(2)
    key = (MINER, node.executor_info.uuid)
    previous = [{"reason_code": "EXECUTOR_UNREACHABLE_BY_MINER"}]
    service.cycle_published_availability[key] = previous
    service.redis_service.publish.side_effect = [receivers, 1, 1]

    await service.publish_machine_specs([node, other], MINER, COLDKEY)

    attempts = [call.args for call in service.redis_service.publish.await_args_list]
    assert attempts[0][1]["pod_states"] == [state.model_dump(mode="json")]
    assert attempts[-1][1]["executor_uuid"] == other.executor_info.uuid
    if isinstance(receivers, Exception):
        assert [channel for channel, _ in attempts] == [MACHINE_SPEC_CHANNEL, MACHINE_SPEC_CHANNEL]
        assert service.cycle_published_availability == {key: previous}
    else:
        assert [channel for channel, _ in attempts] == [MACHINE_SPEC_CHANNEL, POD_STATES_CHANNEL, MACHINE_SPEC_CHANNEL]
        assert attempts[1][1]["pod_states"] == attempts[0][1]["pod_states"]
        for model, (_, message) in zip((ExecutorSpecRequest, PodStatesReport), attempts[:2], strict=True):
            wire = model(**message, validator_hotkey="synthetic-validator").model_dump(mode="json")
            if rental_id:
                assert wire["pod_states"][0]["cleanup_rental_id"] == rental_id
            else:
                assert "cleanup_rental_id" not in wire["pod_states"][0]
        assert service.cycle_published_availability == ({key: []} if receivers else {})


@pytest.mark.asyncio
async def test_the_spec_and_every_pod_states_chunk_of_one_check_carry_the_same_check_start(monkeypatch):
    service = _publisher(monkeypatch)
    started = datetime(2026, 9, 28, 0, 3, 17, tzinfo=UTC)
    states = [
        PodContainerState(pod_id=str(UUID(int=30 + index)), container_state="running", observed_at=SCORED_AT)
        for index in range(3)
    ]
    node = _machine(1, pod_states=states, check_started_at=started)

    await service.publish_machine_specs([node], MINER, COLDKEY)

    sent = [call.args for call in service.redis_service.publish.await_args_list]
    assert [channel for channel, _ in sent][0] == MACHINE_SPEC_CHANNEL
    assert POD_STATES_CHANNEL in [channel for channel, _ in sent]
    assert {data["check_started_at"] for _, data in sent} == {started.isoformat()}
