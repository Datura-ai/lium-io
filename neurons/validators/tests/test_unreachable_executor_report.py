"""An unrented node the miner knows but could not reach gets a failed row, not silence.

The miner answers each wave with the executors that accepted the validator's key (`executors`)
and every executor it lists (`known_executor_ids`, DAH-3338). An id in the second list and not the
first is a node the miner tried and could not reach. For a rented node the wave already writes
RENTED_EXECUTOR_NOT_LISTED (DAH-3558); for an unrented one it wrote nothing, so the node only
"stopped reporting". Prod, 12 Oct 20:24Z on: 5CAJ2tqg's 83963038, 11ac1c1c and 117215b3 got
"failed to register SSH key - executor did not answer" from the central miner on every wave and
not one validation row. With UNREACHABLE_EXECUTOR_REPORT_ENABLED the wave writes one failed row
per such node (EXECUTOR_UNREACHABLE_BY_MINER). Flag off: nothing is added.
"""

from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from datura.requests.miner_requests import AcceptSSHKeyRequest
from protocol.vc_protocol.compute_requests import ManualRentalInfo, RentedExecutorsResponse
from services.task.availability import AvailabilityErrorCode, ReachSource, ReachTarget
from tests.test_rented_executor_not_listed import (
    LISTED,
    MISSING,
    make_payload,
    make_service,
    miner_returned,
    rented,
    request,
    rest_service,  # noqa: F401 - fixture
)

UNREACHABLE = "83963038-0a21-41ab-8d4a-b915cd40702c"


@pytest.fixture
def flag_on(monkeypatch):
    from core.config import settings

    monkeypatch.setattr(settings, "UNREACHABLE_EXECUTOR_REPORT_ENABLED", True)


def accepted(listed_ids, known_ids) -> AcceptSSHKeyRequest:
    return AcceptSSHKeyRequest(executors=miner_returned(*listed_ids), known_executor_ids=known_ids)


def build(msg: AcceptSSHKeyRequest, rented_data=None, executor_id=None):
    return make_service().results.build_unreachable_known_results(make_payload(), rented_data, msg, executor_id)


def test_known_unrented_executor_the_miner_could_not_reach_gets_one_failed_row(flag_on):
    msg = accepted([LISTED], [LISTED, UNREACHABLE])

    results = build(msg, RentedExecutorsResponse(executors={}))

    [result] = results
    assert result.executor_info.uuid == UNREACHABLE
    assert result.score == 0 and result.job_score == 0
    assert result.log_status == "error"
    assert result.spec is None
    assert result.is_rented is False
    assert result.failure_reason_code == AvailabilityErrorCode.EXECUTOR_UNREACHABLE_BY_MINER
    assert result.validation_event.reason_code == "EXECUTOR_UNREACHABLE_BY_MINER"
    [error] = result.availability_errors
    assert error["reach_source"] == ReachSource.MINER
    assert error["reach_target"] == ReachTarget.EXECUTOR_API
    assert "EXECUTOR_UNREACHABLE_BY_MINER" in result.log_text


def test_flag_off_adds_nothing(monkeypatch):
    from core.config import settings

    monkeypatch.setattr(settings, "UNREACHABLE_EXECUTOR_REPORT_ENABLED", False)
    msg = accepted([], [UNREACHABLE])

    results = build(msg)

    assert results == []


def test_miner_without_known_executor_ids_adds_nothing(flag_on):
    msg = accepted([LISTED], None)

    results = build(msg)

    assert results == []


def test_rented_executors_are_left_to_the_not_listed_row(flag_on):
    msg = accepted([LISTED], [LISTED, MISSING])

    results = build(msg, RentedExecutorsResponse(executors={MISSING.upper(): rented()}))

    assert results == []


def test_single_executor_request_reports_nothing(flag_on):
    msg = accepted([], [UNREACHABLE])

    results = build(msg, executor_id=UNREACHABLE)

    assert results == []


def test_uuid_case_does_not_split_a_returned_executor_from_its_known_id(flag_on):
    msg = accepted([LISTED], [LISTED.upper()])

    results = build(msg)

    assert results == []


def test_a_braced_id_in_both_lists_is_not_reported_unreachable(flag_on):
    # the returned executor's id is made canonical; the known list must be too, or the same node reads as unreached
    other = str(uuid4())
    braced = "{" + LISTED.upper() + "}"
    msg = accepted([braced, other], [braced, other])

    results = build(msg, RentedExecutorsResponse(executors={}))

    assert results == []
    assert msg.known_executor_ids == [LISTED.lower(), other]


def test_a_miner_that_reached_none_of_its_nodes_adds_nothing(flag_on):
    ids = [str(uuid4()) for _ in range(3)]
    msg = accepted([], ids)

    results = build(msg, RentedExecutorsResponse(executors={}))

    assert results == []


def test_a_miner_that_reached_one_node_reports_the_rest(flag_on):
    ids = [str(uuid4()) for _ in range(25)]
    msg = accepted(ids[:1], ids)

    results = build(msg, RentedExecutorsResponse(executors={}))

    assert [r.executor_info.uuid for r in results] == ids[1:]


def test_manual_rentals_do_not_hide_an_idle_node_the_miner_could_not_reach(flag_on):
    manual = [str(uuid4()) for _ in range(10)]
    msg = accepted([LISTED], [*manual, LISTED, UNREACHABLE])

    manual_info = {uuid: ManualRentalInfo(gpu_model="NVIDIA H200", gpu_count=8) for uuid in manual}

    results = build(msg, RentedExecutorsResponse(executors={}, manual_rental_executors=manual_info))

    assert [r.executor_info.uuid for r in results] == [UNREACHABLE]


@pytest.mark.asyncio
async def test_rest_zero_executors_writes_no_unreachable_row(rest_service, flag_on):  # noqa: F811
    async def _make_rest_request(method, url, json_data, headers, timeout, log_extra, operation_name):
        if url.endswith("ssh-pubkey-submit"):
            return 200, accepted([], [UNREACHABLE]).model_dump(mode="json")
        return 200, {"message_type": "SSHKeyRemoved"}

    rest_service.rest.request = _make_rest_request

    out = await request(rest_service, RentedExecutorsResponse(executors={}))

    assert [r.log_text for r in out["results"]] == ["Miner returned zero executors in AcceptSSHKeyRequest"]


@pytest.mark.asyncio
async def test_cycle_carries_listed_verdict_and_unreachable_row(rest_service, flag_on):  # noqa: F811
    async def _make_rest_request(method, url, json_data, headers, timeout, log_extra, operation_name):
        if url.endswith("ssh-pubkey-submit"):
            return 200, accepted([LISTED], [LISTED, UNREACHABLE]).model_dump(mode="json")
        return 200, {"message_type": "SSHKeyRemoved"}

    rest_service.rest.request = _make_rest_request

    out = await request(rest_service, RentedExecutorsResponse(executors={}))

    by_uuid = {r.executor_info.uuid: r for r in out["results"]}
    assert set(by_uuid) == {LISTED, UNREACHABLE}
    assert by_uuid[LISTED].score == 1.0
    assert by_uuid[UNREACHABLE].failure_reason_code == "EXECUTOR_UNREACHABLE_BY_MINER"


def test_a_node_the_express_lane_passed_this_cycle_gets_no_unreachable_row(flag_on):
    # A node back from a VM reboot: down when the miner answered the wave, verified by the express lane before
    # the wave finished. The stale row would hide it until the next cycle.
    msg = accepted([LISTED], [LISTED, UNREACHABLE])
    service = make_service()
    payload = make_payload()
    service.spec_publisher.express_published[UNREACHABLE] = payload.job_batch_id
    service.spec_publisher.express_published_miner[UNREACHABLE] = payload.miner_hotkey

    assert service.results.build_unreachable_known_results(payload, RentedExecutorsResponse(executors={}), msg, None) == []

    # a pass for another miner that reports the same uuid hides nothing for this one
    service.spec_publisher.express_published_miner[UNREACHABLE] = "another miner"
    [result] = service.results.build_unreachable_known_results(payload, RentedExecutorsResponse(executors={}), msg, None)
    assert result.executor_info.uuid == UNREACHABLE

    service.spec_publisher.express_published_miner[UNREACHABLE] = payload.miner_hotkey
    service.spec_publisher.express_published[UNREACHABLE] = "an older cycle"
    [result] = service.results.build_unreachable_known_results(payload, RentedExecutorsResponse(executors={}), msg, None)
    assert result.executor_info.uuid == UNREACHABLE


@pytest.mark.asyncio
async def test_an_express_pass_after_the_row_was_built_keeps_it_off_the_publish(flag_on):
    # Review 4582945951: the row is published later (early publish, then the cycle's), so a pass landing in
    # between is checked again there.
    msg = accepted([LISTED], [LISTED, UNREACHABLE])
    service = make_service()
    service.redis_service.publish = AsyncMock(return_value=1)
    payload = make_payload()
    [row] = service.results.build_unreachable_known_results(payload, RentedExecutorsResponse(executors={}), msg, None)
    service.spec_publisher.express_published[UNREACHABLE] = payload.job_batch_id
    service.spec_publisher.express_published_miner[UNREACHABLE] = "another miner"
    service.spec_publisher.express_passed_at[UNREACHABLE] = row.observed_at + 1

    await service.spec_publisher.publish_machine_specs([row], payload.miner_hotkey, payload.miner_coldkey)
    assert service.redis_service.publish.await_count == 1

    service.redis_service.publish.reset_mock()
    service.spec_publisher.express_published_miner[UNREACHABLE] = payload.miner_hotkey
    await service.spec_publisher.publish_machine_specs([row], payload.miner_hotkey, payload.miner_coldkey)
    service.redis_service.publish.assert_not_awaited()


def test_a_node_that_answered_with_a_stale_nonce_is_reported_as_refusing_and_names_the_clock(flag_on):
    """22 Nov: a node answered every upload with 401 "Stale upload nonce" (its clock more than 10 minutes off) and
    the provider was told the miner "could not reach" it. The miner's refused_executors names the answer."""
    msg = AcceptSSHKeyRequest(
        executors=miner_returned(LISTED),
        known_executor_ids=[LISTED, UNREACHABLE],
        refused_executors={UNREACHABLE.upper(): "HTTP 401: Stale upload nonce"},
    )

    [result] = build(msg, RentedExecutorsResponse(executors={}))

    event = result.validation_event
    assert result.failure_reason_code == AvailabilityErrorCode.EXECUTOR_UNREACHABLE_BY_MINER
    assert result.score == 0
    assert event.event == "Miner reached this node, but the node refused the validator's key"
    assert "clock" in event.remediation and "timedatectl" in event.remediation
    assert event.what_we_saw["node_answer"] == "HTTP 401: Stale upload nonce"


def test_a_node_that_does_not_know_the_validator_gets_the_update_command(flag_on):
    msg = AcceptSSHKeyRequest(
        executors=miner_returned(LISTED),
        known_executor_ids=[LISTED, UNREACHABLE],
        refused_executors={UNREACHABLE: 'HTTP 401: {"detail":"Invalid validator signature"}'},
    )

    [result] = build(msg, RentedExecutorsResponse(executors={}))

    assert "docker compose up -d watchtower" in result.validation_event.remediation


def test_a_node_address_that_answers_404_is_named_as_no_executor_there_not_a_refusal(flag_on):
    """26 Nov: a node answered every upload with HTTP 404 and was told it "refused the validator's key", with the
    executor's log as the place to look. The executor never answers that route 404, so its log never saw it."""
    msg = AcceptSSHKeyRequest(
        executors=miner_returned(LISTED),
        known_executor_ids=[LISTED, UNREACHABLE],
        refused_executors={UNREACHABLE: "HTTP 404: Not Found"},
    )

    [result] = build(msg, RentedExecutorsResponse(executors={}))

    event = result.validation_event
    assert result.failure_reason_code == AvailabilityErrorCode.EXECUTOR_UNREACHABLE_BY_MINER
    assert result.score == 0
    assert event.event == "Miner reached this node's address, but no executor answered there"
    assert "refused" not in event.event
    assert "docker ps" in event.remediation and "EXTERNAL_PORT" in event.remediation
    assert "ss -ltnp" not in event.remediation
    assert event.what_we_saw["node_answer"] == "HTTP 404: Not Found"


def test_a_node_the_miner_did_not_hear_from_keeps_the_could_not_reach_event(flag_on):
    msg = AcceptSSHKeyRequest(
        executors=miner_returned(LISTED),
        known_executor_ids=[LISTED, UNREACHABLE],
        refused_executors={},
    )

    [result] = build(msg, RentedExecutorsResponse(executors={}))

    assert result.validation_event.event == "Miner could not reach this node to install the validator's key"
    assert "node_answer" not in result.validation_event.what_we_saw
    assert all(step in result.validation_event.remediation for step in ("docker ps", "EXTERNAL_PORT", "curl -i"))


SECOND = "5d1c4a3e-7b20-4a8f-9c11-2f6e0d9b7a41"


def test_a_miner_whose_nodes_all_refused_the_key_reports_each_refusal(flag_on):
    # review at 70e7c4e: no node took the key, but a refusal is an answer, so the miner was up and reached them both
    msg = AcceptSSHKeyRequest(
        executors=[],
        known_executor_ids=[UNREACHABLE, SECOND],
        refused_executors={UNREACHABLE: "HTTP 401: Stale upload nonce", SECOND: "HTTP 500: boom"},
    )

    results = build(msg, RentedExecutorsResponse(executors={}))

    by_uuid = {r.executor_info.uuid: r for r in results}
    assert set(by_uuid) == {UNREACHABLE, SECOND}
    assert all(r.score == 0 for r in results)
    assert by_uuid[UNREACHABLE].validation_event.what_we_saw["node_answer"] == "HTTP 401: Stale upload nonce"
    assert by_uuid[SECOND].validation_event.what_we_saw["node_answer"] == "HTTP 500: boom"
    assert "The executor answered: HTTP 500: boom." in by_uuid[SECOND].validation_event.remediation


@pytest.mark.asyncio
async def test_rest_answer_where_every_node_refused_writes_a_row_per_node_not_a_miner_failure(
    rest_service, flag_on  # noqa: F811
):
    async def _make_rest_request(method, url, json_data, headers, timeout, log_extra, operation_name):
        if url.endswith("ssh-pubkey-submit"):
            msg = AcceptSSHKeyRequest(
                executors=[],
                known_executor_ids=[UNREACHABLE, SECOND],
                refused_executors={UNREACHABLE: "HTTP 401: Stale upload nonce", SECOND: "HTTP 401: Stale upload nonce"},
            )
            return 200, msg.model_dump(mode="json")
        return 200, {"message_type": "SSHKeyRemoved"}

    rest_service.rest.request = _make_rest_request

    out = await request(rest_service, RentedExecutorsResponse(executors={}))

    assert {r.executor_info.uuid for r in out["results"]} == {UNREACHABLE, SECOND}
    assert {r.validation_event.event for r in out["results"]} == {
        "Miner reached this node, but the node refused the validator's key"
    }
