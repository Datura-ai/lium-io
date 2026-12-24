"""DAH-5037: a default-job (filler) container that exits at start carries its last log lines."""

from unittest.mock import AsyncMock, Mock

import pytest
from payload_models.payloads import WorkloadKind
from services.docker_service import (
    ImageExitedDuringKeyInjection,
    _attach_filler_log_tail,
    _explain_add_public_keys_failure,
)
from services.rental_docker_sdk import ContainerStateSnapshot

EXITED = ContainerStateSnapshot(
    status="exited", running=False, restarting=False, exit_code=1, restart_count=0, error=None, oom_killed=False
)


def _client(log_tail: str | None = None, log_error: Exception | None = None) -> Mock:
    client = Mock()
    client.inspect_container_state = AsyncMock(return_value=EXITED)
    client.container_log_tail = AsyncMock(return_value=log_tail, side_effect=log_error)
    return client


async def _explain(
    client: Mock, workload_kind: WorkloadKind, environment: dict[str, str] | None = None
) -> Exception:
    explained = await _explain_add_public_keys_failure(
        client, container_name="c1", image="jetskipool/jetski-miner:latest", cause=RuntimeError("exec failed"), log_extra={}
    )
    await _attach_filler_log_tail(
        explained, client, container_name="c1", workload_kind=workload_kind, environment=environment, log_extra={}
    )
    return explained


@pytest.mark.asyncio
async def test_customer_rental_exit_at_start_never_reads_the_log() -> None:
    client = _client(log_tail="renter secret output")

    explained = await _explain(client, WorkloadKind.CUSTOMER_RENTAL)

    assert isinstance(explained, ImageExitedDuringKeyInjection)
    assert explained.log_tail == ""
    client.container_log_tail.assert_not_called()
