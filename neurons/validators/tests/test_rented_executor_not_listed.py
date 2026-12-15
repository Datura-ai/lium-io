"""DAH-3558: a rented node the miner left out of its answer gets a failed row, not silence.

A rented node the miner does not put in AcceptSSHKeyRequest.executors gets no pipeline, and
the wave writes nothing about it (the measurement is in the PR body). The wave writes one failed
result (score 0, RENTED_EXECUTOR_NOT_LISTED, availability error) per rented executor of the miner
that the backend lists and the miner did not return.

The helper tests drive `build_not_listed_rented_results` directly (pure, like the manual-rental
synthesis next to it); the last tests drive the REST path end to end, so the empty-answer guard
and the result list are checked where the cycle reads them.
"""

import time
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from datura.requests.miner_requests import AcceptSSHKeyRequest, ExecutorSSHInfo
from payload_models.payloads import MinerJobRequestPayload
from protocol.vc_protocol.compute_requests import (
    ManualRentalInfo,
    RentedExecutor,
    RentedExecutorsResponse,
    RentedPod,
)
from services.miner_service import MinerService
from services.task.availability import (
    AvailabilityErrorCode,
    ReachSource,
    ReachTarget,
    silence_availability_errors_on_our_own_outage,
)
from tests.test_express_lane import _cycle_inputs, _executor_info, _job_result

MINER_HOTKEY = "5MinerHotkeyAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
OTHER_MINER_HOTKEY = "5OtherMinerHotkeyBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB"
MISSING = "700fea51-83d4-4404-88d9-167bb320c960"
LISTED = "2b02e4e0-e0cc-4833-bc62-98f018404d69"


def make_payload() -> MinerJobRequestPayload:
    return MinerJobRequestPayload(
        job_batch_id="2026-09-16 13:21:48",
        miner_hotkey=MINER_HOTKEY,
        miner_coldkey="5ColdkeyCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC",
        miner_address="192.0.2.10",
        miner_port=8091,
    )


def rented(*, miner_hotkey: str = MINER_HOTKEY, address: str = "198.51.100.7", port: str = "8001") -> RentedExecutor:
    return RentedExecutor(
        miner_hotkey=miner_hotkey,
        executor_ip_address=address,
        executor_ip_port=port,
        pods=[RentedPod(pod_id="pod-1", container_name="pod_pod-1")],
    )


def miner_returned(*executor_ids: str) -> list[ExecutorSSHInfo]:
    return [_executor_info(executor_id) for executor_id in executor_ids]


def make_service() -> MinerService:
    return MinerService(
        ssh_service=Mock(), task_service=Mock(), redis_service=Mock(), attestation_service=Mock()
    )


def missed_last_cycle(service: MinerService, *executor_ids: str) -> MinerService:
    """The one-cycle grace reports a node from its second consecutive miss: record the first."""
    service.results.rented_missed_last_cycle[MINER_HOTKEY] = set(executor_ids)
    return service


def build(service: MinerService, rented_data: RentedExecutorsResponse, *, listed_ids=(LISTED,), executor_id=None):
    return service.results.build_not_listed_rented_results(make_payload(), rented_data, miner_returned(*listed_ids), executor_id)


# --- the helper -----------------------------------------------------------------------------


def test_rented_executor_the_miner_left_out_gets_one_failed_row():
    """The regression: 700fea51, 16 Sep 13:21Z. The backend lists it as rented; the miner answered
    with its other executors only. Today the cycle writes nothing about it."""
    rented_data = RentedExecutorsResponse(executors={MISSING: rented(), LISTED: rented()})

    results = build(missed_last_cycle(make_service(), MISSING), rented_data)

    assert [r.executor_info.uuid for r in results] == [MISSING]
    result = results[0]
    assert result.score == 0 and result.job_score == 0
    assert result.log_status == "error"
    assert result.failure_reason_code == AvailabilityErrorCode.RENTED_EXECUTOR_NOT_LISTED
    assert result.is_rented is True
    # the backend skips its executor upsert on a null spec: a synthetic spec would flip the row
    assert result.spec is None
    # address and port come from the backend's rented list: the miner handed over nothing
    assert result.executor_info.address == "198.51.100.7"
    assert result.executor_info.port == 8001
    [error] = result.availability_errors
    assert error["reason_code"] == "RENTED_EXECUTOR_NOT_LISTED"
    assert error["reach_source"] == ReachSource.MINER
    assert error["reach_target"] == ReachTarget.EXECUTOR_API
    assert result.validation_event is not None
    assert result.validation_event.reason_code == "RENTED_EXECUTOR_NOT_LISTED"
    assert "RENTED_EXECUTOR_NOT_LISTED" in result.log_text
    assert "pod-1" in result.log_text


def test_listed_other_miners_and_manual_rentals_are_left_alone():
    other = str(uuid4())
    manual = str(uuid4())
    rented_data = RentedExecutorsResponse(
        executors={
            LISTED: rented(),
            other: rented(miner_hotkey=OTHER_MINER_HOTKEY),
            manual: rented(),
        },
        manual_rental_executors={manual: ManualRentalInfo(gpu_model="NVIDIA H200", gpu_count=8)},
    )

    assert build(make_service(), rented_data) == []


def test_uuid_case_does_not_split_a_listed_executor_from_its_rental():
    rented_data = RentedExecutorsResponse(executors={LISTED.upper(): rented()})

    assert build(make_service(), rented_data, listed_ids=(LISTED,)) == []


def test_single_executor_request_reports_nothing():
    """The express lane and a rental key-submit ask the miner for one executor and keep their own
    bounded retry when the miner does not return it (DAH-2958); only the cycle's whole-miner
    request writes the outage row."""
    rented_data = RentedExecutorsResponse(executors={MISSING: rented()})

    assert build(make_service(), rented_data, listed_ids=(), executor_id=MISSING) == []
    assert make_service().results.has_not_listed_rented_executors(make_payload(), rented_data, [], MISSING) is False


def test_probe_agrees_with_the_builder():
    service = make_service()
    rented_data = RentedExecutorsResponse(executors={MISSING: rented(), LISTED: rented()})

    assert service.results.has_not_listed_rented_executors(make_payload(), rented_data, miner_returned(LISTED), None) is True
    assert service.results.has_not_listed_rented_executors(make_payload(), rented_data, miner_returned(LISTED, MISSING), None) is False
    assert service.results.has_not_listed_rented_executors(make_payload(), None, [], None) is False


def test_one_cycle_grace_reports_a_rented_node_from_its_second_consecutive_miss():
    """5GN5FgYk/aad247c2, 19 Oct 14:16Z: left out of one answer, back in the next. 86 of 347 rows that day."""
    service = make_service()
    rented_data = RentedExecutorsResponse(executors={MISSING: rented(), LISTED: rented()})

    first = build(service, rented_data)
    back = build(service, rented_data, listed_ids=(LISTED, MISSING))
    missed_again = build(service, rented_data)
    second = build(service, rented_data)

    assert first == [] and back == [] and missed_again == []
    assert [r.executor_info.uuid for r in second] == [MISSING]


# --- the DAH-2748 outage silencer ------------------------------------------------------------


def _ssh_unreachable_result(executor_id: str):
    result = _job_result(executor_id)
    result.availability_errors = [{"reason_code": "EXECUTOR_SSH_UNREACHABLE", "reach_source": "validator"}]
    return result


def _reached_result(executor_id: str):
    result = _job_result(executor_id)
    result.availability_errors = []
    return result


def test_not_listed_rows_do_not_tip_the_outage_ratio():
    """Regression (review round 2): the not-listed rows carry an availability error the validator
    never measured, and they counted on both sides of the DAH-2748 ratio. One miner dropping eight
    rented nodes at once then read as our own outage and silenced a real SSH failure elsewhere."""
    rented_data = RentedExecutorsResponse(executors={str(uuid4()): rented() for _ in range(8)})
    not_listed = build(missed_last_cycle(make_service(), *rented_data.executors), rented_data, listed_ids=())
    assert len(not_listed) == 8
    ssh_failure = _ssh_unreachable_result(str(uuid4()))
    cycle = not_listed + [ssh_failure] + [_reached_result(str(uuid4())) for _ in range(5)]

    silenced = silence_availability_errors_on_our_own_outage(cycle)

    assert silenced == 0
    assert ssh_failure.availability_errors == [
        {"reason_code": "EXECUTOR_SSH_UNREACHABLE", "reach_source": "validator"}
    ]
    assert all(row.availability_errors for row in not_listed)


def test_not_listed_rows_are_not_silenced_and_do_not_pad_the_checked_count():
    """The other side of the ratio: eight validator connects failed out of ten, our own outage.
    The not-listed rows neither dilute that share nor lose their error: the miner's answer is not
    a reading our egress can explain."""
    rented_data = RentedExecutorsResponse(executors={str(uuid4()): rented() for _ in range(20)})
    not_listed = build(missed_last_cycle(make_service(), *rented_data.executors), rented_data, listed_ids=())
    assert len(not_listed) == 20
    ssh_failures = [_ssh_unreachable_result(str(uuid4())) for _ in range(8)]
    reached = [_reached_result(str(uuid4())) for _ in range(2)]

    silenced = silence_availability_errors_on_our_own_outage(not_listed + ssh_failures + reached)

    assert silenced == 10
    assert all(result.availability_errors is None for result in ssh_failures + reached)
    assert all(row.availability_errors[0]["reason_code"] == "RENTED_EXECUTOR_NOT_LISTED" for row in not_listed)


# --- through the REST path -------------------------------------------------------------------


@pytest.fixture
def rest_service(mocker, monkeypatch, tmp_path):
    import services.file_encrypt_service as file_encrypt_service

    # the cycle inputs name a job-files directory that must exist; keep it under pytest's tmp_path
    monkeypatch.setattr(file_encrypt_service, "JOB_FILES_ROOT", tmp_path)
    my_key = Mock(ss58_address="validator-hotkey")
    my_key.sign.return_value = b"\x01\x02\x03"
    mocker.patch(
        "core.config.Settings.get_bittensor_wallet",
        return_value=Mock(get_hotkey=Mock(return_value=my_key)),
    )
    ssh_service = mocker.Mock()
    ssh_service.generate_ssh_key.return_value = (b"---PRIV---", b"ssh-ed25519 pub")
    ssh_service.decrypt_payload.return_value = "---DECRYPTED-PRIV---"
    task_service = mocker.Mock()

    async def create_task(miner_info, executor_info, **_):
        return _job_result(executor_info.uuid)

    task_service.create_task = AsyncMock(side_effect=create_task)
    service = MinerService(
        ssh_service=ssh_service,
        task_service=task_service,
        redis_service=mocker.AsyncMock(),
        attestation_service=Mock(maybe_issue_nonce=AsyncMock(return_value=None)),
    )
    mocker.patch("services.miner_service.measure_and_attach", AsyncMock())

    def miner_returns(*executor_ids: str):
        async def _make_rest_request(method, url, json_data, headers, timeout, log_extra, operation_name):
            if url.endswith("ssh-pubkey-submit"):
                return 200, AcceptSSHKeyRequest(executors=miner_returned(*executor_ids)).model_dump(mode="json")
            return 200, {"message_type": "SSHKeyRemoved"}

        service.rest.request = _make_rest_request

    service.miner_returns = miner_returns
    return service


async def request(service: MinerService, rented_data: RentedExecutorsResponse):
    return await service.request_job_to_miner(
        payload=make_payload(),
        encrypted_files=_cycle_inputs().encrypted_files,
        rented_data=rented_data,
        default_docker_image_digests={},
    )


@pytest.mark.asyncio
async def test_cycle_result_carries_the_listed_verdict_and_the_missing_rented_node(rest_service):
    rest_service.miner_returns(LISTED)
    missed_last_cycle(rest_service, MISSING)
    rented_data = RentedExecutorsResponse(executors={MISSING: rented(), LISTED: rented()})

    out = await request(rest_service, rented_data)

    by_uuid = {r.executor_info.uuid: r for r in out["results"]}
    assert set(by_uuid) == {LISTED, MISSING}
    assert by_uuid[LISTED].score == 1.0
    assert by_uuid[MISSING].failure_reason_code == "RENTED_EXECUTOR_NOT_LISTED"
    # the pipeline ran for the listed executor only: the missing node is never contacted
    assert rest_service.task_service.create_task.await_count == 1


@pytest.mark.asyncio
async def test_one_cycle_grace_a_miner_answering_zero_executors_twice_gets_the_row_on_the_second(rest_service):
    rest_service.miner_returns()
    rented_data = RentedExecutorsResponse(executors={MISSING: rented()})

    first = await request(rest_service, rented_data)
    second = await request(rest_service, rented_data)

    assert MISSING not in [r.executor_info.uuid for r in first["results"]]
    assert [r.executor_info.uuid for r in second["results"]] == [MISSING]
    assert second["results"][0].failure_reason_code == "RENTED_EXECUTOR_NOT_LISTED"


@pytest.mark.asyncio
async def test_a_miner_whose_only_rented_node_is_down_gets_a_row_for_the_node_not_a_miner_failure(rest_service):
    """Zero executors used to end as one miner-level failure row (uuid 1111-…) and nothing about
    the node; now the node gets its own row."""
    rest_service.miner_returns()
    missed_last_cycle(rest_service, MISSING)
    rented_data = RentedExecutorsResponse(executors={MISSING: rented()})

    out = await request(rest_service, rented_data)

    assert [r.executor_info.uuid for r in out["results"]] == [MISSING]
    assert out["results"][0].failure_reason_code == "RENTED_EXECUTOR_NOT_LISTED"


# --- DAH-6596: a row older than an express pass in the same wave ----------------------------------


@pytest.mark.asyncio
async def test_a_not_listed_row_built_before_a_same_wave_express_pass_is_not_published():
    """16 Nov: the wave built the row at 19:09:53, the express lane passed the node at 19:13:54 and 19:14:48 under the
    same cycle id, and the row published at 19:17:23 turned the node red again while its pod kept running."""
    service = missed_last_cycle(make_service(), MISSING)
    service.redis_service.publish = AsyncMock(return_value=1)
    payload = make_payload()
    [row] = build(service, RentedExecutorsResponse(executors={MISSING: rented(), LISTED: rented()}))
    service.spec_publisher.express_published[MISSING] = payload.job_batch_id
    service.spec_publisher.express_published_miner[MISSING] = payload.miner_hotkey
    service.spec_publisher.express_passed_at[MISSING] = row.observed_at + 1

    await service.spec_publisher.publish_machine_specs([row], payload.miner_hotkey, payload.miner_coldkey)

    service.redis_service.publish.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["built_after_the_pass", "pass_in_an_older_cycle", "pass_for_another_miner"])
async def test_a_not_listed_row_newer_than_any_express_pass_still_publishes(case):
    service = missed_last_cycle(make_service(), MISSING)
    service.redis_service.publish = AsyncMock(return_value=1)
    payload = make_payload()
    [row] = build(service, RentedExecutorsResponse(executors={MISSING: rented(), LISTED: rented()}))
    service.spec_publisher.express_published[MISSING] = payload.job_batch_id
    service.spec_publisher.express_published_miner[MISSING] = payload.miner_hotkey
    service.spec_publisher.express_passed_at[MISSING] = row.observed_at + 1
    if case == "built_after_the_pass":
        service.spec_publisher.express_passed_at[MISSING] = row.observed_at - 1
    elif case == "pass_in_an_older_cycle":
        service.spec_publisher.express_published[MISSING] = "2026-09-16 13:06:48"
    else:
        service.spec_publisher.express_published_miner[MISSING] = OTHER_MINER_HOTKEY

    await service.spec_publisher.publish_machine_specs([row], payload.miner_hotkey, payload.miner_coldkey)

    assert service.redis_service.publish.await_count == 1


@pytest.mark.asyncio
async def test_an_express_pass_while_the_wave_runs_its_other_nodes_makes_the_row_stale(rest_service):
    # review 4601831891: the row is built after the miner's whole task run; it says what the miner answered before it
    rest_service.miner_returns(LISTED)
    missed_last_cycle(rest_service, MISSING)
    payload = make_payload()

    async def create_task(miner_info, executor_info, **_):
        # the express lane passes the missing node while the wave checks the listed one
        rest_service.spec_publisher.express_published[MISSING] = payload.job_batch_id
        rest_service.spec_publisher.express_published_miner[MISSING] = payload.miner_hotkey
        rest_service.spec_publisher.express_passed_at[MISSING] = time.monotonic()
        return _job_result(executor_info.uuid)

    rest_service.task_service.create_task = AsyncMock(side_effect=create_task)

    out = await request(rest_service, RentedExecutorsResponse(executors={MISSING: rented(), LISTED: rented()}))

    [row] = [r for r in out["results"] if r.executor_info.uuid == MISSING]
    assert rest_service.spec_publisher._express_passed_after_miner_answer(row, payload.miner_hotkey)
