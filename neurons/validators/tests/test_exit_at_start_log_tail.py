"""DAH-5037, DAH-8874: a container that exits at start carries its last log lines."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from services import docker_service
from services.docker_service import (
    ImageExitedDuringKeyInjection,
    _attach_exit_log_tail,
    _exit_log_tail,
    _explain_add_public_keys_failure,
)
from services.rental_docker_sdk import ContainerStateSnapshot, RentalDockerSdkClient

EXITED = ContainerStateSnapshot(
    status="exited", running=False, restarting=False, exit_code=1, restart_count=0, error=None, oom_killed=False
)


def _client(log_tail: str | None = None, log_error: Exception | None = None) -> Mock:
    client = Mock()
    client.inspect_container_state = AsyncMock(return_value=EXITED)
    client.container_log_tail = AsyncMock(return_value=log_tail, side_effect=log_error)
    return client


async def _explain(client: Mock, environment: dict[str, str] | None = None) -> Exception:
    explained = await _explain_add_public_keys_failure(
        client, container_name="c1", image="jetskipool/jetski-miner:latest", cause=RuntimeError("exec failed"), log_extra={}
    )
    await _attach_exit_log_tail(
        explained, client, container_name="c1", environment=environment, log_extra={}
    )
    return explained


@pytest.mark.asyncio
async def test_exit_at_start_carries_the_log_tail_outside_the_error() -> None:
    explained = await _explain(_client(log_tail="error: missing --pool\n"))

    assert isinstance(explained, ImageExitedDuringKeyInjection)
    assert "exited right after start (exit_code=1)" in str(explained)
    assert explained.log_tail == "error: missing --pool"
    # the backend's GPU-fault check reads `error`; a printed NVML line there could deactivate the node
    assert "missing --pool" not in str(explained)


@pytest.mark.asyncio
async def test_log_tail_redacts_the_job_environment() -> None:
    client = _client(log_tail="key=sk-secret-123 pool=stratum://p:1 empty= gpus=1 of 1\n")

    explained = await _explain(
        client,
        environment={"DOLPHIN_API_KEY": "sk-secret-123", "POOL": "stratum://p:1", "E": "", "N": "1"},
    )

    assert explained.log_tail == "key=*** pool=*** empty= gpus=1 of 1"


@pytest.mark.asyncio
async def test_unreadable_log_keeps_the_exit_message() -> None:
    explained = await _explain(_client(log_error=RuntimeError("logs 500")))

    assert isinstance(explained, ImageExitedDuringKeyInjection)
    assert not explained.log_tail


@pytest.mark.asyncio
async def test_a_stalled_log_read_ends_early_and_is_tried_only_once_more(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docker_service, "CONTAINER_LOG_TAIL_TIMEOUT_S", 0.01)
    monkeypatch.setattr(docker_service, "EXIT_LOG_TAIL_REREAD_DELAYS_S", (0, 0, 0))
    reads = 0

    async def stalled_read(**_kwargs: object) -> str:
        nonlocal reads
        reads += 1
        await asyncio.Event().wait()
        return ""

    client = _client()
    client.container_log_tail = stalled_read

    explained = await _explain(client)
    log_tail = await asyncio.wait_for(
        _exit_log_tail(explained, client, container_name="c1", environment=None, log_extra={}), 5
    )

    assert not log_tail
    assert reads == 2


@pytest.mark.asyncio
async def test_after_a_failed_log_read_an_empty_one_is_the_last(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docker_service, "EXIT_LOG_TAIL_REREAD_DELAYS_S", (0, 0, 0))
    client = _client()
    client.container_log_tail = AsyncMock(side_effect=[RuntimeError("logs 500"), "", "late line"])

    explained = await _explain(client)
    log_tail = await _exit_log_tail(explained, client, container_name="c1", environment=None, log_extra={})

    assert not log_tail
    assert client.container_log_tail.await_count == 2


@pytest.mark.asyncio
async def test_sdk_log_tail_asks_docker_for_both_streams_and_decodes_bad_bytes() -> None:
    api_client = Mock()
    api_client.logs = Mock(return_value=b"bad \xff byte\n")

    tail = await RentalDockerSdkClient(api_client).container_log_tail(container_name="c1", lines=20)

    assert tail == "bad � byte\n"
    api_client.logs.assert_called_once_with("c1", stdout=True, stderr=True, tail=20)


@pytest.mark.asyncio
async def test_log_tail_redacts_the_kept_lines_of_a_multiline_secret() -> None:
    # docker cut the tail inside the value: only its last lines are left, so the whole value never matches
    client = _client(log_tail="key-line-2\nkey-line-3\nexit 1\n")

    explained = await _explain(
        client, environment={"SSH_KEY": "key-line-1\nkey-line-2\nkey-line-3"}
    )

    assert explained.log_tail == "***\n***\nexit 1"


@pytest.mark.asyncio
async def test_log_tail_redacts_an_indented_secret_line_at_the_start_of_the_tail() -> None:
    client = _client(log_tail="  indented-secret\nexit 1\n")

    explained = await _explain(client, environment={"CONFIG": "a: 1\n  indented-secret"})

    assert explained.log_tail == "***\nexit 1"
