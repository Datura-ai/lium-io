from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from datura.requests.miner_requests import (
    AcceptSSHKeyRequest,
    ExecutorSSHInfo,
    RequestType,
)

from core.config import settings
from payload_models.payloads import MinerJobRequestPayload
from protocol.vc_protocol.compute_requests import (
    RentedExecutor,
    RentedExecutorsResponse,
    RentedPod,
)
from services.miner_service import MinerService
from services.task.result_handler import ResultHandler


def _executor(executor_id: str) -> ExecutorSSHInfo:
    return ExecutorSSHInfo(
        uuid=executor_id,
        address="127.0.0.1",
        port=22,
        ssh_username="root",
        ssh_port=22,
        python_path="/usr/bin/python3",
        root_dir="/tmp",
    )


def _rented_data(
    *,
    rented_ids: list[str] | None = None,
    paused_ids: list[str] | None = None,
) -> RentedExecutorsResponse:
    executors = {
        executor_id: RentedExecutor(
            miner_hotkey="miner-hotkey",
            executor_ip_address="127.0.0.1",
            executor_ip_port="22",
            pods=[
                RentedPod(
                    pod_id=f"pod-{executor_id}",
                    container_name=f"pod_{executor_id}",
                )
            ],
        )
        for executor_id in rented_ids or []
    }
    return RentedExecutorsResponse(
        executors=executors,
        banned_guids=[],
        new_rentals_paused_executor_ids=paused_ids or [],
    )


def _payload() -> MinerJobRequestPayload:
    return MinerJobRequestPayload(
        job_batch_id="2026-05-28 00:00:00",
        miner_hotkey="miner-hotkey",
        miner_coldkey="miner-coldkey",
        miner_address="127.0.0.1",
        miner_port=8091,
    )


def _accepted_response(*executor_ids: str) -> AcceptSSHKeyRequest:
    return AcceptSSHKeyRequest(
        message_type=RequestType.AcceptSSHKeyRequest,
        executors=[_executor(executor_id) for executor_id in executor_ids],
    )


def _keypair() -> MagicMock:
    keypair = MagicMock()
    keypair.ss58_address = "validator-hotkey"
    keypair.sign.return_value = b"\x01" * 64
    return keypair


def _wallet(keypair: MagicMock) -> MagicMock:
    wallet = MagicMock()
    wallet.get_hotkey.return_value = keypair
    return wallet


def _miner_service() -> MinerService:
    service = MinerService.__new__(MinerService)
    service.ssh_service = MagicMock()
    service.ssh_service.generate_ssh_key.return_value = (
        b"private-key",
        b"public-key",
    )
    service.task_service = MagicMock()
    service.redis_service = MagicMock()
    service.attestation_service = MagicMock()
    # request_job_to_miner awaits this before submitting the SSH key (G3);
    # None = no attestation event, the legacy path.
    service.attestation_service.maybe_issue_nonce = AsyncMock(return_value=None)
    # __new__ skips __init__: give the service the lane map _claim_for_cycle reads (DAH-2958)
    service.in_flight = {}
    service.express_queued = frozenset()
    service.miners_awaiting_wave_list = {}
    # the one-cycle not-listed grace (DAH-4829) reads this on every answer
    service.rented_missed_last_cycle = {}
    return service


async def _create_task_result(**kwargs):
    return SimpleNamespace(executor_info=kwargs["executor_info"], score=1)


def test_rented_executors_response_defaults_new_rentals_paused_executor_ids():
    """Older backend responses without paused IDs remain compatible."""
    result = RentedExecutorsResponse.model_validate({"executors": {}})

    assert result.new_rentals_paused_executor_ids == []


def test_rented_executors_response_parses_new_rentals_paused_executor_ids():
    """Backend paused executor IDs are available to incentive handling."""
    result = RentedExecutorsResponse.model_validate(
        {
            "executors": {},
            "new_rentals_paused_executor_ids": ["paused-executor"],
        }
    )

    assert result.new_rentals_paused_executor_ids == ["paused-executor"]


FILLER_ID = "6f1c2a3e-0b4d-4e5f-8a9b-1c2d3e4f5a6b"


def test_a_reply_without_filler_entries_lists_none():
    assert RentedExecutorsResponse.model_validate({"executors": {}}).fillers_by_executor == {}


def test_a_filler_entry_parses_and_keeps_an_unknown_error_type_as_text():
    result = RentedExecutorsResponse.model_validate(
        {
            "executors": {},
            "fillers_by_executor": {
                "node-1": [
                    {"filler_id": FILLER_ID, "container_name": "filler_1", "gpu_count": 4, "error_type": "some_new_value"}
                ],
                "node-2": [{"filler_id": FILLER_ID, "container_name": "filler_2", "gpu_count": None}],
            },
        }
    )

    first = result.fillers_by_executor["node-1"][0]
    assert (str(first.filler_id), first.container_name, first.gpu_count, first.error_type) == (
        FILLER_ID,
        "filler_1",
        4,
        "some_new_value",
    )
    assert result.fillers_by_executor["node-2"][0].error_type is None


def _filler_flag(fillers_by_executor: dict | None) -> bool:
    payload: dict = {"executors": {}}
    if fillers_by_executor is not None:
        payload["fillers_by_executor"] = fillers_by_executor
    context = SimpleNamespace(
        state=SimpleNamespace(rented_data=RentedExecutorsResponse.model_validate(payload)),
    )
    return ResultHandler._is_filler_low_output(context, _executor("node-1"))


@pytest.mark.parametrize(
    ("fillers_by_executor", "flagged"),
    [
        ({"node-1": [{"filler_id": FILLER_ID, "container_name": "f", "gpu_count": 8, "error_type": "low_output"}]}, True),
        (
            {
                "node-1": [
                    {"filler_id": FILLER_ID, "container_name": "a", "gpu_count": 4},
                    {"filler_id": FILLER_ID, "container_name": "b", "gpu_count": 4, "error_type": "low_output"},
                ]
            },
            True,
        ),
        (None, False),
        ({"node-1": [{"filler_id": FILLER_ID, "container_name": "f", "gpu_count": 8, "error_type": None}]}, False),
        ({"node-1": [{"filler_id": FILLER_ID, "container_name": "f", "gpu_count": 8, "error_type": "other"}]}, False),
        ({"node-2": [{"filler_id": FILLER_ID, "container_name": "f", "gpu_count": 8, "error_type": "low_output"}]}, False),
    ],
    ids=["low_output", "one_of_two_entries", "field_missing", "null", "unknown_value", "another_node"],
)
def test_only_a_low_output_entry_on_the_node_flags_it(fillers_by_executor, flagged):
    assert _filler_flag(fillers_by_executor) is flagged


def test_rented_executors_response_defaults_provider_discord_connected_executor_ids_to_unknown():
    """Older backend responses without Discord executor IDs remain non-penalizing."""
    result = RentedExecutorsResponse.model_validate({"executors": {}})

    assert result.provider_discord_connected_executor_ids is None


def test_rented_executors_response_parses_provider_discord_connected_executor_ids():
    """Backend Discord executor IDs are available to incentive handling."""
    result = RentedExecutorsResponse.model_validate(
        {
            "executors": {},
            "provider_discord_connected_executor_ids": ["discord-executor"],
        }
    )

    assert result.provider_discord_connected_executor_ids == ["discord-executor"]


def test_rented_executors_response_defaults_default_job_owner_by_executor():
    """Older backend responses without default-job owners remain compatible."""
    result = RentedExecutorsResponse.model_validate({"executors": {}})

    assert result.default_job_owner_by_executor == {}


def test_rented_executors_response_parses_default_job_owner_by_executor():
    """Default-job owners are parsed leniently so an unknown future value cannot break the whole response."""
    result = RentedExecutorsResponse.model_validate(
        {
            "executors": {},
            "default_job_owner_by_executor": {
                "miner-executor": "miner",
                "lium-executor": "lium",
                "future-executor": "partner",
            },
        }
    )

    assert result.default_job_owner_by_executor == {
        "miner-executor": "miner",
        "lium-executor": "lium",
        "future-executor": "partner",
    }


def test_get_default_job_owner_returns_owner_or_none():
    """The accessor used by ResultHandler returns the owner for a known executor, None otherwise."""
    result = RentedExecutorsResponse(
        executors={},
        default_job_owner_by_executor={"miner-executor": "miner"},
    )

    assert result.get_default_job_owner("miner-executor") == "miner"
    assert result.get_default_job_owner("unknown-executor") is None


def test_result_handler_treats_missing_provider_discord_list_as_connected():
    """Missing backend field means unknown, so do not penalize during rollout."""
    context = SimpleNamespace(
        state=SimpleNamespace(rented_data=RentedExecutorsResponse.model_validate({"executors": {}})),
        executor=SimpleNamespace(uuid="executor-with-unknown-discord"),
    )

    assert ResultHandler._get_provider_discord_connected(context) is True


def test_result_handler_reads_provider_discord_connected_executor_ids():
    """A present backend list determines whether an executor provider has Discord."""
    connected_context = SimpleNamespace(
        state=SimpleNamespace(
            rented_data=RentedExecutorsResponse(
                executors={},
                provider_discord_connected_executor_ids=["connected-executor"],
            )
        ),
        executor=SimpleNamespace(uuid="connected-executor"),
    )
    disconnected_context = SimpleNamespace(
        state=SimpleNamespace(
            rented_data=RentedExecutorsResponse(
                executors={},
                provider_discord_connected_executor_ids=["connected-executor"],
            )
        ),
        executor=SimpleNamespace(uuid="disconnected-executor"),
    )

    assert ResultHandler._get_provider_discord_connected(connected_context) is True
    assert ResultHandler._get_provider_discord_connected(disconnected_context) is False


@pytest.mark.asyncio
async def test_rest_request_job_validates_paused_unrented_executors(monkeypatch):
    """The REST miner path also validates paused executors."""
    service = _miner_service()
    service.task_service.create_task = AsyncMock(side_effect=_create_task_result)
    service._generate_auth_headers = MagicMock(return_value={})
    service._make_rest_request = AsyncMock(
        return_value=(
            200,
            _accepted_response(
                "paused-executor",
                "available-executor",
            ).model_dump(mode="json"),
        )
    )
    service._remove_ssh_key_via_rest = AsyncMock()
    keypair = _keypair()
    rented_data = _rented_data(paused_ids=["paused-executor"])

    monkeypatch.setattr(settings, "JOB_TIME_OUT", 300)
    monkeypatch.setattr(
        type(settings),
        "get_bittensor_wallet",
        lambda self: _wallet(keypair),
    )

    result = await service._request_job_to_miner(
        _payload(),
        MagicMock(),
        rented_data,
        {},
    )

    assert [job.executor_info.uuid for job in result["results"]] == ["paused-executor", "available-executor"]
    created_executor_ids = [
        call.kwargs["executor_info"].uuid
        for call in service.task_service.create_task.call_args_list
    ]
    assert created_executor_ids == ["paused-executor", "available-executor"]


@pytest.mark.asyncio
async def test_each_check_gets_the_time_the_miner_answered_with_the_address_it_checks(monkeypatch):
    """The backend weighs a moved node's missing default job against its latest address edit by this time, so it is the
    miner's answer (the address every check connects to), never later than the check itself."""
    service = _miner_service()
    task_started: list[tuple[datetime, datetime]] = []

    async def create_task(**kwargs):
        task_started.append((kwargs["check_started_at"], datetime.now(UTC)))
        return await _create_task_result(**kwargs)

    service.task_service.create_task = AsyncMock(side_effect=create_task)
    service._generate_auth_headers = MagicMock(return_value={})
    service._make_rest_request = AsyncMock(return_value=(200, _accepted_response("node").model_dump(mode="json")))
    service._remove_ssh_key_via_rest = AsyncMock()
    keypair = _keypair()
    monkeypatch.setattr(settings, "JOB_TIME_OUT", 300)
    monkeypatch.setattr(type(settings), "get_bittensor_wallet", lambda self: _wallet(keypair))
    asked_at = datetime.now(UTC)

    result = await service._request_job_to_miner(_payload(), MagicMock(), _rented_data(paused_ids=[]), {})

    assert len(result["results"]) == 1
    [(check_started_at, started)] = task_started
    assert asked_at <= check_started_at <= started


def test_rented_executors_response_defaults_provider_email_held_executor_ids():
    result = RentedExecutorsResponse.model_validate({"executors": {}})

    assert result.provider_email_held_executor_ids == []


def test_rented_executors_response_parses_provider_email_held_executor_ids():
    result = RentedExecutorsResponse.model_validate(
        {"executors": {}, "provider_email_held_executor_ids": ["held-executor"]}
    )

    assert result.provider_email_held_executor_ids == ["held-executor"]
