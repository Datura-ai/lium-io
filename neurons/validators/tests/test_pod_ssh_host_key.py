"""Per-pod SSH host key: derivation, and pod_ssh_host_key.sh run as a real subprocess."""
import shlex
from types import SimpleNamespace
from unittest.mock import AsyncMock

import asyncssh
import pytest
from cryptography.hazmat.primitives import serialization
from services.pod_ssh_host_key import derive_pod_ssh_host_key

SECRET = "test-master-secret-32-chars-long!!"
POD_ID = "00000000-0000-0000-0000-0000000000aa"


def _public_of(private_openssh: str) -> str:
    key = serialization.load_ssh_private_key(private_openssh.encode(), password=None)
    return key.public_key().public_bytes(
        serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
    ).decode()


def test_derived_host_key_differs_between_pods():
    first = derive_pod_ssh_host_key(SECRET, POD_ID)

    other = derive_pod_ssh_host_key(SECRET, "00000000-0000-0000-0000-0000000000bb")

    assert first.public_openssh != other.public_openssh


@pytest.mark.asyncio
@pytest.mark.parametrize("status,refused,fallback_status", [(0, False, 0), (1, False, 0), (0, True, 0), (1, False, 1)])
async def test_install_uses_existing_ssh_and_keeps_private_key_out_of_command(monkeypatch, status, refused, fallback_status):
    from core.config import settings
    from services.docker_service import DockerService

    monkeypatch.setattr(settings, "VOLUME_MASTER_SECRET", SECRET)
    service = object.__new__(DockerService)
    ssh = SimpleNamespace(run=AsyncMock(return_value=SimpleNamespace(exit_status=status)))
    ssh.run.side_effect = asyncssh.ChannelOpenError(1, "refused") if refused else None
    container = "pod name';$(touch /tmp/unwanted)"

    fallback = AsyncMock(return_value=SimpleNamespace(exit_status=fallback_status))
    await service.install_pod_ssh_host_key(
        ssh, docker_client=SimpleNamespace(exec_in_container=fallback), container_name=container, pod_id=POD_ID, log_extra={},
    )
    assert fallback.await_count == (status != 0 or refused)
    if fallback.await_count:
        assert fallback.await_args.args[0].stdin == ssh.run.call_args.kwargs["input"]

    args, kwargs = ssh.run.call_args
    argv = shlex.split(args[0])
    host_key = derive_pod_ssh_host_key(SECRET, POD_ID)
    assert argv[:6] == ["/usr/bin/docker", "exec", "-i", "-u", "0", container]
    assert argv[-1] == host_key.public_openssh
    assert host_key.private_openssh not in args[0]
    assert _public_of(kwargs.pop("input")) == host_key.public_openssh
    assert kwargs == {"check": False}
    ssh.run.assert_awaited_once()
