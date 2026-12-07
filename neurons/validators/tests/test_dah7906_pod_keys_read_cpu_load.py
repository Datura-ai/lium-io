"""DAH-7906: a renter's own CPU load slowing the in-pod keys read is keys unknown, not the node unreachable."""
from types import SimpleNamespace

import pytest
from neurons.validators.src.services.task.checks.rented_machine import (
    POD_KEYS_READ_TIMEOUT_SECONDS,
    PodRunningAndAuthorizedKeys,
    _check_pod_running_and_read_authorized_keys,
)

from tests.test_gpu_usage_check import _scored_ctx, _snapshot_with_pod
from tests.test_rented_pod_restarting_verdict import _rented_cycle


class BusyPodSSH:
    """The host answers; the exec inside the pod is held up until the host-side bound ends it (exit 124)."""

    def __init__(self):
        self.commands = []

    async def run(self, command):
        self.commands.append(command)
        if "docker ps" in command:
            return SimpleNamespace(stdout="cid", stderr="", exit_status=0)
        if "docker inspect" in command:
            return SimpleNamespace(stdout="false\n", stderr="", exit_status=0)
        if command.startswith(f"timeout -k 5 {POD_KEYS_READ_TIMEOUT_SECONDS} "):
            return SimpleNamespace(stdout="", stderr="", exit_status=124)
        raise TimeoutError("unbounded in-pod read held up by the pod's CPU load")


@pytest.mark.asyncio
async def test_a_keys_read_the_pods_load_holds_up_is_bounded_on_the_host_and_reads_as_unknown():
    ssh = BusyPodSSH()
    result = await _check_pod_running_and_read_authorized_keys(ssh, "pod_x")
    assert (result.running, result.authorized_keys, result.restarting) == (True, None, False)
    assert any("cat /root/.ssh/authorized_keys" in c and c.startswith("timeout ") for c in ssh.commands)


@pytest.mark.asyncio
async def test_a_rented_node_whose_keys_read_was_unknown_keeps_a_running_pods_verdict(context_factory):
    unknown_ctx = _scored_ctx(context_factory, rented_data=_snapshot_with_pod(last_verifyx_download_speed=800.0))
    plain_ctx = _scored_ctx(context_factory, rented_data=_snapshot_with_pod(last_verifyx_download_speed=800.0))

    unknown = await _rented_cycle(unknown_ctx, PodRunningAndAuthorizedKeys(running=True, authorized_keys=None))
    plain = await _rented_cycle(plain_ctx, PodRunningAndAuthorizedKeys(running=True, authorized_keys=[]))

    assert (unknown.passed, unknown.halt, unknown.updates["rented"]) == (plain.passed, plain.halt, True)
    assert unknown.event.reason_code == plain.event.reason_code
    assert unknown.event.reason_code != "EXECUTOR_TRANSPORT_UNREACHABLE"
