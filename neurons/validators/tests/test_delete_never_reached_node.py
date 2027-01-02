"""DAH-7816: a delete that never reached the node answers ExecutorUnreachable; one that failed on the node stays
UnknownError.

The backend reads any other failed delete of the current send as the node answering it (so not dark). Before this
change an SSH connect timeout to a dark node and a docker rm that timed out on a live node both answered
"Unknown Error delete_container", so the backend could not tell them apart.
"""

# ruff: noqa: F811 — the docker_service fixture is imported from test_docker_service
from __future__ import annotations

from unittest.mock import AsyncMock, Mock

import pytest
from payload_models.payloads import FailedContainerErrorCodes, FailedContainerRequest

from services.attestation_service import AttestationError
from tests.test_delete_drops_dirty_volume import _delete, _delete_payload, _host_answers, _wire_delete
from tests.test_docker_service import docker_service, mock_dependencies  # noqa: F401


@pytest.mark.asyncio
async def test_an_ssh_connect_timeout_answers_executor_unreachable(docker_service, monkeypatch):
    _wire_delete(docker_service, monkeypatch, _host_answers())
    monkeypatch.setattr("services.docker_service.asyncssh.connect", Mock(side_effect=TimeoutError("connect timed out")))

    result = await _delete(docker_service, _delete_payload())

    assert isinstance(result, FailedContainerRequest)
    assert result.error_code == FailedContainerErrorCodes.ExecutorUnreachable
    assert result.msg == "Error: Executor unreachable"  # the backend's stored "Executor unreachable" signature


@pytest.mark.asyncio
async def test_a_docker_rm_timeout_after_the_connect_stays_unknown_error(docker_service, monkeypatch):
    _wire_delete(docker_service, monkeypatch, _host_answers())
    monkeypatch.setattr(docker_service, "_force_remove_or_kill", AsyncMock(side_effect=TimeoutError("docker rm")))

    result = await _delete(docker_service, _delete_payload())

    assert isinstance(result, FailedContainerRequest)
    assert result.error_code == FailedContainerErrorCodes.UnknownError
    assert result.msg.startswith("Unknown Error delete_container")


@pytest.mark.asyncio
async def test_a_failed_attestation_before_the_connect_answers_executor_unreachable(docker_service, monkeypatch):
    _wire_delete(docker_service, monkeypatch, _host_answers())
    monkeypatch.setattr(
        docker_service, "_prepare_known_hosts_policy", AsyncMock(side_effect=AttestationError("no quote"))
    )

    result = await _delete(docker_service, _delete_payload())

    assert result.error_code == FailedContainerErrorCodes.ExecutorUnreachable


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stop_error", "reported"),
    [
        ("cannot stop container: pod_x: tried to kill container, but did not receive an exit event", True),
        ("Timeout opening channel.", False),
    ],
)
async def test_a_link_dropped_after_dockerd_refused_the_stop_still_reports_the_refusal(
    docker_service, monkeypatch, stop_error, reported
):
    _wire_delete(docker_service, monkeypatch, _host_answers())
    # the SDK stop runs when the first wipe did not
    monkeypatch.setattr(docker_service, "_wipe_volume", AsyncMock(return_value=False))
    client = docker_service.rental_docker_client_factory.client
    monkeypatch.setattr(client, "stop", AsyncMock(side_effect=Exception(f"Docker SDK stop failed: {stop_error}")))
    dropped = Exception("Docker SDK remove container failed: Timeout opening channel.")
    monkeypatch.setattr(client, "remove_container", AsyncMock(side_effect=dropped))

    result = await _delete(docker_service, _delete_payload())

    assert result.error_code == FailedContainerErrorCodes.UnknownError
    refusal = f"Docker SDK stop failed: {stop_error}; then: " if reported else ""
    assert result.msg == f"Unknown Error delete_container: {refusal}{dropped}"
