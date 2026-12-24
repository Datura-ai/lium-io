import asyncio
import subprocess
import time
from types import SimpleNamespace

import pytest
from core.docker_utils import DockerCommand
from services.executor_connectivity import container_runner, dind_probe
from services.executor_connectivity import orchestrator as orchestrator_module


@pytest.mark.asyncio
async def test_a_container_list_that_never_answers_reads_as_unknown(monkeypatch):
    # prod 23 Dec 2026: one node's Docker never answered, and its miner's nodes lost the RoCE probe in every cycle
    monkeypatch.setattr(orchestrator_module, "CONTAINER_LIST_CALL_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(orchestrator_module, "CONTAINER_LIST_SSH_GRACE_SECONDS", 0)

    class SilentSSH:
        async def run(self, command):
            await asyncio.Event().wait()

    async with asyncio.timeout(2):
        assert await orchestrator_module.ports_held_by_containers(SilentSSH()) is None


@pytest.mark.parametrize("hung_call", ["ps", "inspect"])
def test_the_node_itself_ends_a_container_list_that_hangs(tmp_path, hung_call):
    docker = tmp_path / "docker"
    docker.write_text(f'#!/bin/sh\n[ "$1" != {hung_call} ] || exec sleep 20\necho a\n')
    docker.chmod(0o755)
    command = DockerCommand.host_port_bindings(1).replace("/usr/bin/docker", str(docker))

    # a docker left alive keeps the output open, and this read then lasts the full 20 s
    started = time.monotonic()
    completed = subprocess.run(["bash", "-c", command], capture_output=True, text=True)

    # 137: GNU `timeout` sent SIGKILL; 124: the Rust coreutils of newer Ubuntu
    assert completed.returncode in (124, 137) and completed.stdout == ""
    assert time.monotonic() - started < 10


async def _remove_with_port_check(ssh, name):
    await container_runner.ContainerRunner().cleanup(ssh, name)


async def _remove_with_dind_probe(ssh, name):
    await dind_probe.DindVerifier(ssh_service=None)._remove_container(ssh, name, {})


@pytest.mark.asyncio
@pytest.mark.parametrize("remove", [_remove_with_port_check, _remove_with_dind_probe])
async def test_a_removal_that_never_answers_does_not_hold_the_check(monkeypatch, remove):
    monkeypatch.setattr(dind_probe, "REMOVE_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(dind_probe, "REMOVE_SSH_GRACE_SECONDS", 0)

    class SilentSSH:
        async def run(self, command):
            await asyncio.Event().wait()

    async with asyncio.timeout(2):
        await remove(SilentSSH(), "port_test_1")


@pytest.mark.asyncio
@pytest.mark.parametrize("remove", [_remove_with_port_check, _remove_with_dind_probe])
async def test_the_node_itself_ends_a_removal_that_hangs(monkeypatch, tmp_path, caplog, remove):
    finished = tmp_path / "finished"
    monkeypatch.setattr(dind_probe, "REMOVE_TIMEOUT_SECONDS", 1)
    monkeypatch.setattr(
        DockerCommand, "remove_with_volumes", lambda name: f"sh -c 'sleep 2; touch {finished}'"
    )

    class LocalNode:
        async def run(self, command):
            process = await asyncio.create_subprocess_exec("bash", "-c", command)
            status = await process.wait()
            # asyncssh reports a command that a signal ended as -1
            return SimpleNamespace(exit_status=-1 if status < 0 else status)

    async with asyncio.timeout(10):
        await remove(LocalNode(), "port_test_1")

    await asyncio.sleep(2)  # a removal still running would finish in this time
    assert not finished.exists()
    assert "removal" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("remove", [_remove_with_port_check, _remove_with_dind_probe])
@pytest.mark.parametrize("exit_status, is_reported", [(124, True), (137, True), (-1, True), (0, False), (1, False)])
async def test_a_removal_the_node_ended_is_reported(caplog, remove, exit_status, is_reported):
    class NodeSSH:
        async def run(self, command):
            return SimpleNamespace(exit_status=exit_status)

    await remove(NodeSSH(), "port_test_1")

    assert ("removal" in caplog.text) is is_reported
