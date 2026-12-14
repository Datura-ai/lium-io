"""A customer create asks the host's dockerd for its version first, and fails at once when it does not answer.

A hung dockerd answered nothing, yet the create went on to remove the fillers and pull the image, each waiting on
the daemon for minutes before the create failed. The liveness read is the create's first daemon call: on no answer
the create fails at `host_docker_unresponsive`, before any filler removal or pull, and the node is held until a
rental probe passes (the existing host-fault path).
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from payload_models.payloads import ContainerCreated, FailedContainerRequest, WorkloadKind
from test_deploy_optimizations import _docker_client, _patch_happy, _payload, _run, _ssh_client, _ssh_result

import services.docker_service as ds_module
from services.docker_service import (
    HOST_DOCKER_LIVENESS_COMMAND,
    HOST_DOCKER_UNRESPONSIVE_STEP,
    RENTAL_PROBE_FAILED_PREFIX,
    DockerService,
)

pytestmark = pytest.mark.real_docker_liveness


@pytest.fixture(autouse=True)
def _short_liveness_bound(monkeypatch):
    monkeypatch.setattr(ds_module, "HOST_DOCKER_LIVENESS_TIMEOUT_SECONDS", 0.05)


@pytest.fixture
def svc():
    redis = Mock(
        get=AsyncMock(return_value=None),
        mget=AsyncMock(side_effect=lambda keys: [None] * len(keys)),
        set=AsyncMock(),
        delete=AsyncMock(),
        write_atomically=AsyncMock(),
        get_rented_machine=AsyncMock(return_value=None),
        rented_machines_synced=AsyncMock(return_value=True),
    )
    return DockerService(ssh_service=Mock(), redis_service=redis, attestation_service=Mock())


def _host(svc, monkeypatch, docker_version):
    # a customer create on a host whose `docker version` is answered by `docker_version(cmd)`
    ssh_client = _ssh_client(inspect_exit=1)  # image not on the host: the create would pull it
    _patch_happy(svc, monkeypatch, ssh_client)
    removal = AsyncMock(
        return_value=ds_module.FillerRemovalAtSshConnect(
            listed_id_by_filler_name={}, removed_cleanly_without_volume_rm=False
        )
    )
    monkeypatch.setattr(svc, "remove_fillers_at_ssh_connect", removal)
    default_run = ssh_client.run.side_effect

    async def run(cmd, *args, **kwargs):
        if cmd == HOST_DOCKER_LIVENESS_COMMAND:
            return await docker_version(cmd)
        return default_run(cmd, *args, **kwargs)

    ssh_client.run.side_effect = run
    return ssh_client, removal


async def _hangs(cmd):
    await asyncio.Event().wait()


async def _answers(cmd):
    return _ssh_result(exit_status=0, stdout="27.3.1\n")


@pytest.mark.asyncio
async def test_a_hung_dockerd_fails_the_create_before_filler_removal_and_pull(svc, monkeypatch):
    _, removal = _host(svc, monkeypatch, _hangs)

    result = await _run(svc, _payload(workload_kind=WorkloadKind.CUSTOMER_RENTAL))

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == HOST_DOCKER_UNRESPONSIVE_STEP
    removal.assert_not_awaited()
    assert _docker_client(svc).pulled_images == []
    svc.clean_existing_containers.assert_not_awaited()
    # the existing host-fault hold: the node scores 0 until a rental probe passes on it
    key, value = svc.redis_service.set.await_args.args
    assert key == f"{RENTAL_PROBE_FAILED_PREFIX}:{result.executor_id}"
    assert value.endswith(HOST_DOCKER_UNRESPONSIVE_STEP)


@pytest.mark.asyncio
async def test_a_dockerd_that_answers_changes_nothing(svc, monkeypatch):
    ssh_client, _ = _host(svc, monkeypatch, _answers)

    result = await _run(svc, _payload(workload_kind=WorkloadKind.CUSTOMER_RENTAL))

    assert isinstance(result, ContainerCreated)
    # a create that pulls removes the fillers in its cleanup step after the pull
    assert _docker_client(svc).pulled_images
    svc.clean_existing_containers.assert_awaited()
    assert [c.args[0] for c in ssh_client.run.await_args_list].count(HOST_DOCKER_LIVENESS_COMMAND) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        _ssh_result(exit_status=1, stderr="Cannot connect to the Docker daemon"),
        _ssh_result(exit_status=0, stdout=""),
    ],
)
async def test_a_daemon_that_is_down_or_answers_nothing_is_refused(answer):
    ssh_client = _ssh_client()
    ssh_client.run.side_effect = lambda cmd, *a, **k: answer

    with pytest.raises(RuntimeError):
        await DockerService._require_host_docker_answers(ssh_client)


@pytest.mark.asyncio
async def test_a_filler_create_does_not_read_the_daemon(svc, monkeypatch):
    ssh_client, _ = _host(svc, monkeypatch, _hangs)

    result = await _run(svc, _payload(workload_kind=WorkloadKind.FILLER))

    assert not isinstance(result, FailedContainerRequest) or result.failure_step != HOST_DOCKER_UNRESPONSIVE_STEP
    assert HOST_DOCKER_LIVENESS_COMMAND not in [c.args[0] for c in ssh_client.run.await_args_list]
