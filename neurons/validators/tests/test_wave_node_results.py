"""DAH-8886: the open wave's result of each node, whether the wave checked it or the express lane did."""

import pytest
from datura.requests.miner_requests import ExecutorSSHInfo
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse, RentedPod
from services.node_check_locks import NodeOfMiner
from services.task.messages import CYCLE_END_READ_REASONS, PortCountMessages
from services.task.models import VALIDATOR_REDIS_UNAVAILABLE, JobResult
from services.wave_node_results import REASONS_WITHOUT_A_VERDICT, WaveNodeResults, has_verdict

NODE = "0b0e6c0c-5f0e-4f5e-9d0a-2c1b7a3d4e5f"
NODE_OF_MINER = NodeOfMiner.of("miner-a", NODE)
EARLIER_BATCH = "2026-12-24 11:00:00"
WAVE_BATCH = "2026-12-24 15:00:00"


def _rented_node(**gpu_count_by_pod: int | None) -> RentedExecutor:
    pods = [RentedPod(pod_id=pod, container_name=pod, gpu_count=count) for pod, count in gpu_count_by_pod.items()]
    return RentedExecutor(miner_hotkey="miner-a", executor_ip_address="10.0.0.5", executor_ip_port="8080", pods=pods)


def _listing(**terms: object) -> ExecutorSSHInfo:
    return ExecutorSSHInfo(
        **{
            "uuid": NODE, "address": "10.0.0.5", "port": 8080, "ssh_username": "root", "ssh_port": 2200,
            "python_path": "/usr/bin/python3", "root_dir": "/root/app", "price_per_gpu": 1.0, **terms,
        }
    )


def _result(run_id: int | None, *, passed: bool = True, batch: str = WAVE_BATCH, **fields: object) -> JobResult:
    score = 1.0 if passed else 0.0
    return JobResult(
        **{
            "spec": {"gpu": {"count": 1, "details": [{"uuid": "GPU-1"}]}}, "executor_info": _listing(),
            "score": score, "job_score": score, "job_batch_id": batch, "log_status": "info", "log_text": "x",
            "gpu_model": "NVIDIA H100 80GB HBM3", "gpu_count": 1, "run_id": run_id, **fields,
        }
    )


def _open_wave(published_gpu_uuids: dict[str, set[str]] | None = None, **rented: object) -> WaveNodeResults:
    wave_results = WaveNodeResults(published_gpu_uuids or {})
    wave_results.open(WAVE_BATCH, RentedExecutorsResponse(**{"executors": {}, **rented}))
    return wave_results


@pytest.mark.parametrize(("wave_run_id", "express_run_id"), [(1, 2), (2, 1)])
def test_the_later_check_of_a_node_wins_whichever_is_recorded_last(wave_run_id: int, express_run_id: int) -> None:
    wave_results = _open_wave()
    wave_row = _result(wave_run_id, passed=False)
    wave_results.record_express_check(NODE_OF_MINER, "coldkey", _result(express_run_id, batch=EARLIER_BATCH))
    wave_results.record_wave_check(NODE_OF_MINER, "coldkey", wave_row)

    [row] = wave_results.with_newer_express_results("miner-a", [wave_row])

    assert row.run_id == max(wave_run_id, express_run_id)
    assert row.job_batch_id == WAVE_BATCH


@pytest.mark.parametrize(
    ("wave_row_fields", "idle_checks_passed"),
    [
        ({}, ["rental_probe", "verifyx", "port"]),
        ({"spec": {"gpu": {"count": 1, "details": [{"uuid": "GPU-2"}]}}}, ["verifyx", "port"]),
        ({"is_rented": True}, ["verifyx", "port"]),
        ({"passed": False}, ["verifyx", "port"]),
    ],
    ids=["same-node-state", "other-cards", "rented-before", "failed-before"],
)
def test_a_later_pass_keeps_the_idle_checks_an_earlier_pass_of_the_same_cards_proved(
    wave_row_fields: dict[str, object], idle_checks_passed: list[str]
) -> None:
    wave_results = _open_wave()
    wave_row = _result(1, idle_checks_passed=["rental_probe", "verifyx"], **wave_row_fields)
    wave_results.record_wave_check(NODE_OF_MINER, "coldkey", wave_row)

    published = wave_results.record_express_check(
        NODE_OF_MINER, "coldkey", _result(2, idle_checks_passed=["verifyx", "port"])
    )

    [row] = wave_results.with_newer_express_results("miner-a", [wave_row])
    assert published.idle_checks_passed == row.idle_checks_passed == idle_checks_passed


def test_an_express_result_is_paid_by_the_rented_list_of_the_wave_it_counts_for() -> None:
    wave_results = _open_wave(maintenance_executor_ids=[NODE], spot_executor_ids=[NODE])

    paid = wave_results.record_express_check(NODE_OF_MINER, "coldkey", _result(1, batch=EARLIER_BATCH))

    assert (paid.job_batch_id, paid.is_spot, paid.spec["is_spot"]) == (WAVE_BATCH, True, True)
    assert paid.is_in_maintenance is True


def test_an_express_result_replaces_a_row_built_from_the_miners_earlier_answer() -> None:
    wave_results = _open_wave()
    answer_row = _result(None, passed=False)
    wave_results.record_express_check(NODE_OF_MINER, "coldkey", _result(1))

    [row] = wave_results.with_newer_express_results("miner-a", [answer_row])

    assert row.run_id == 1


def test_a_node_the_miners_job_never_answered_for_gets_its_express_row() -> None:
    wave_results = _open_wave()
    wave_results.record_express_check(NODE_OF_MINER, "coldkey", _result(1))

    assert [row.run_id for row in wave_results.with_newer_express_results("miner-a", [])] == [1]
    assert wave_results.with_newer_express_results("miner-b", []) == []


def test_a_check_that_ends_after_the_wave_closed_is_not_recorded() -> None:
    wave_results = _open_wave()
    wave_results.close()

    wave_results.record_express_check(NODE_OF_MINER, "coldkey", _result(1))

    assert not wave_results.has_check(NODE_OF_MINER)


def test_a_wave_check_of_an_earlier_cycle_is_not_recorded_in_the_open_wave() -> None:
    wave_results = _open_wave()

    wave_results.record_wave_check(NODE_OF_MINER, "coldkey", _result(1, batch=EARLIER_BATCH))

    assert not wave_results.has_check(NODE_OF_MINER)


@pytest.mark.parametrize("reason", sorted(REASONS_WITHOUT_A_VERDICT))
def test_a_check_without_a_verdict_never_replaces_one_with_a_verdict(reason: str) -> None:
    wave_results = _open_wave()
    wave_results.record_express_check(NODE_OF_MINER, "coldkey", _result(1))

    wave_results.record_wave_check(NODE_OF_MINER, "coldkey", _result(2, passed=False, failure_reason_code=reason))

    assert wave_results.express_result(NODE_OF_MINER).run_id == 1


@pytest.mark.parametrize(
    "unfinished",
    [
        {"session_lost_in_port_check": True},
        {"failure_reason_code": VALIDATOR_REDIS_UNAVAILABLE},
        {"failure_reason_code": PortCountMessages.VERDICT_WITHHELD_PORT_CHECK_DEFERRED.reason},
        {"failure_reason_code": "GPU_POWER_TIER_STATE_UNKNOWN"},
        {"failure_reason_code": "SCRAPE_GPU_RESET_IN_PROGRESS"},
        *({"failure_reason_code": reason} for reason in sorted(CYCLE_END_READ_REASONS)),
    ],
    ids=lambda fields: str(next(iter(fields.values()))),
)
def test_an_unfinished_check_has_no_verdict(unfinished: dict[str, object]) -> None:
    assert not has_verdict(_result(1, passed=False, **unfinished))


def test_a_failed_check_has_a_verdict() -> None:
    assert has_verdict(_result(1, passed=False, failure_reason_code="GPU_LOST"))


def test_an_ordinary_node_is_not_left_to_the_wave() -> None:
    wave_results = _open_wave({NODE: {"gpu-1"}})
    wave_results.note_listings("miner-a", [_listing()])

    assert not wave_results.must_be_judged_by_wave(NODE_OF_MINER, "coldkey", _result(1))


@pytest.mark.parametrize(
    "rented",
    [
        {"banned_guids": ["GPU-1"]},
        {"banned_provider_guids": ["GPU-1"]},
        {"banned_hotkeys": ["miner-a"]},
        {"banned_coldkeys": ["coldkey"]},
        {"gpu_splitting_config": {NODE: 1}},
    ],
    ids=["banned-gpu", "banned-provider-gpu", "banned-hotkey", "banned-coldkey", "splitting-changed"],
)
def test_a_node_the_waves_rented_list_singles_out_is_left_to_the_wave(rented: dict[str, object]) -> None:
    assert _open_wave(**rented).must_be_judged_by_wave(NODE_OF_MINER, "coldkey", _result(1))


@pytest.mark.parametrize(
    "terms",
    [
        {"price_per_gpu": 2.0},
        {"address": "10.0.0.6"},
        {"port": 8081},
        {"ssh_port": 2201},
        {"port_range": "40000-40010"},
        {"port_mappings": "[[40000, 40001]]"},
        {"expected_ssh_host_key": "key"},
    ],
    ids=lambda terms: next(iter(terms)),
)
def test_a_result_of_another_listing_than_the_waves_is_left_to_the_wave(terms: dict[str, object]) -> None:
    wave_results = _open_wave()
    wave_results.record_express_check(NODE_OF_MINER, "coldkey", _result(1))

    wave_results.note_listings("miner-a", [_listing(**terms)])

    assert not wave_results.has_check(NODE_OF_MINER)  # recorded before the miner answered: dropped
    assert wave_results.must_be_judged_by_wave(NODE_OF_MINER, "coldkey", _result(2))


def test_an_executor_id_two_miners_list_is_left_to_the_wave() -> None:
    wave_results = _open_wave()
    wave_results.note_listings("miner-a", [_listing()])

    wave_results.note_listings("miner-b", [_listing()])

    assert wave_results.must_be_judged_by_wave(NODE_OF_MINER, "coldkey", _result(1))


def test_a_changed_gpu_set_is_left_to_the_wave_even_between_two_waves() -> None:
    wave_results = _open_wave({NODE: {"gpu-before"}})
    wave_results.close()

    assert wave_results.must_be_judged_by_wave(NODE_OF_MINER, "coldkey", _result(1))


def test_a_fabric_host_is_known_in_the_next_wave_before_its_check() -> None:
    efa_port = {"driver": "efa", "state": "4: ACTIVE"}
    wave_results = _open_wave()
    fabric_result = _result(1, spec={"gpu": {"count": 1}, "infiniband_ports": [efa_port]})
    wave_results.record_wave_check(NODE_OF_MINER, "coldkey", fabric_result)

    wave_results.open(WAVE_BATCH, RentedExecutorsResponse(executors={}))

    assert wave_results.is_fabric_host(NODE)


@pytest.mark.parametrize(
    ("rental_now", "has_changed"),
    [
        (_rented_node(pod_1=2), False),
        (_rented_node(pod_1=4), True),
        (_rented_node(pod_1=None), True),
        (_rented_node(pod_2=2), True),
        (None, True),
    ],
    ids=["same", "more-gpus", "unknown-gpus", "another-pod", "rental-ended"],
)
def test_a_rental_is_the_same_only_with_the_same_pods_and_gpu_count(
    rental_now: RentedExecutor | None, has_changed: bool
) -> None:
    wave_results = _open_wave(executors={NODE.upper(): _rented_node(pod_1=2)})
    rented_now = RentedExecutorsResponse(executors={NODE: rental_now} if rental_now else {})

    assert wave_results.has_rental_changed_since_start(NODE, rented_now) is has_changed
    wave_results.note_cycle_recorded()
    assert not wave_results.has_rental_changed_since_start(NODE, rented_now)


@pytest.mark.parametrize(
    ("at_start", "rental_the_check_read", "is_another"),
    [
        ({}, {"is_rented": False, "rental_pod_ids": []}, False),
        ({}, {"is_rented": True, "rental_pod_ids": ["pod_1"], "rented_gpu_count": 2}, True),
        ({"pod_1": 2}, {"is_rented": True, "rental_pod_ids": ["pod_1"], "rented_gpu_count": 2}, False),
        ({"pod_1": 2}, {"is_rented": True, "rental_pod_ids": ["pod_1"], "rented_gpu_count": 4}, True),
        ({"pod_1": 2}, {"is_rented": True, "rental_pod_ids": None}, False),
        ({"pod_1": 2}, {"passed": False, "is_rented": False, "rental_pod_ids": []}, True),
        ({"pod_1": 2}, {"passed": False, "is_rented": False, "rental_pod_ids": None}, False),
    ],
    ids=["free", "rented-during-the-check", "same", "more-gpus", "manual-rental", "failed-after-it-ended", "failed-early"],
)
def test_a_check_that_read_another_rental_than_the_cycles_is_told_apart(
    at_start: dict[str, int], rental_the_check_read: dict[str, object], is_another: bool
) -> None:
    wave_results = _open_wave(executors={NODE: _rented_node(**at_start)} if at_start else {})

    assert wave_results.was_checked_under_another_rental(NODE, _result(1, **rental_the_check_read)) is is_another
