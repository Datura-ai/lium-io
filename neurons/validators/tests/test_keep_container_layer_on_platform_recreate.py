"""A recreate the platform starts itself keeps the renter's container layer.

Recorded sequence (Dec 2026; ids and renter data left out): the node came back with its GPU set moved, the
backend's automatic reboot sent a create for the pod on the new cards, the validator parked the running container
(kept_unmounted_<pod>_<time>), started the replacement from the template image and removed the parked one. Everything
the renter had installed outside /root (the volume) was gone. Now a create with `keep_container_layer` commits the
parked container first and starts the replacement from that commit; a commit that fails leaves the pod as it was.
The renter's own reboot keeps its meaning: a fresh start from the image.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from payload_models.payloads import ContainerCreated, FailedContainerRequest
from test_dah2740_edit_park_then_swap import (  # noqa: F401 — _parked_at is the autouse fixed park time
    _docker,
    _edit_payload,
    _kept,
    _parked_at,
    _pod_name,
    _run,
    _ssh_recording,
)
from test_deploy_optimizations import _patch_happy, _ssh_result

from helpers import no_host_start_lock, shared_pod_start_stop_lock
from services import redis_service as redis_service_module
from services.docker_service import DockerService

GIB = 1024**3


def _keep_layer_host(ssh, payload, *, labelled=None, run_image="lium-flattened:abc", written=4 * GIB, free=100 * GIB,
                     history="lium-pod-layer|3221225472\n|77000000\n"):
    """The host's answers to the checks before the commit and the measure after it: the parked container's
    request-image label, the image it runs from and its written bytes; the node's free disk; the commit's history."""
    answer = ssh.run.side_effect

    def _side(cmd, *args, **kwargs):
        if cmd.startswith("/usr/bin/docker inspect --size -f"):
            ssh.commands.append(cmd)
            label = payload.docker_image if labelled is None else labelled
            return _ssh_result(stdout=f"{label}|{run_image}|{written}\n")
        if "df -P -B1" in cmd:
            ssh.commands.append(cmd)
            return _ssh_result(stdout=f"Filesystem 1-blocks Used Available Capacity Mounted\n/dev/x 1 1 {free} 1% /hostfs\n")
        if cmd.startswith("/usr/bin/docker history"):
            ssh.commands.append(cmd)
            return _ssh_result(stdout=history)
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side


def _storage_limit_gb(svc) -> float:
    return svc._run_rental_docker_create_with_port_retry.await_args.kwargs["run_spec"].storage_limit_gb


@pytest.fixture
def svc():
    service = DockerService(ssh_service=Mock(), redis_service=Mock(mget=AsyncMock(side_effect=lambda keys: [None] * len(keys)), set=AsyncMock(), write_atomically=AsyncMock(), get_rented_machine=AsyncMock(return_value=None), rented_machines_synced=AsyncMock(return_value=True)), attestation_service=Mock())
    service.redis_service.pod_start_stop_lock = shared_pod_start_stop_lock({})
    service._hold_pod_start_host_lock = no_host_start_lock
    service._read_host_pid_max = AsyncMock(return_value=4_194_304)
    service._read_host_ram_kib = AsyncMock(return_value=None)
    return service


def _started_image(svc) -> str:
    return svc._run_rental_docker_create_with_port_retry.await_args.kwargs["run_spec"].image


@pytest.mark.asyncio
async def test_a_platform_recreate_starts_the_replacement_from_a_commit_of_the_parked_container(svc, monkeypatch):
    payload = _edit_payload(keep_container_layer=True)
    ssh = _ssh_recording()
    _keep_layer_host(ssh, payload)
    _patch_happy(svc, monkeypatch, ssh)
    name, parked = _pod_name(payload), _kept(payload)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    layer = f"lium-pod-layer-{payload.pod_id}"
    commit = (
        f"/usr/bin/docker commit -m lium-pod-layer --change 'LABEL lium.pod-layer={payload.pod_id}' id-{name} {layer}"
    )
    # committed by the parked container's own ID, after it was stopped, before the replacement, labelled with the pod
    assert _docker(ssh.commands, "commit") == [commit]
    assert ssh.commands.index(f"/usr/bin/docker stop -t 10 {parked}") < ssh.commands.index(commit)
    assert _started_image(svc) == layer
    # the parked container goes once the replacement runs, as on any edit; its layer lives on in the commit
    assert _docker(ssh.commands, "rm -fv")[-1] == f"/usr/bin/docker rm -fv id-{name}"


@pytest.mark.parametrize("flag", [None, False])
@pytest.mark.asyncio
async def test_the_renters_own_reboot_still_starts_fresh_from_the_image(svc, monkeypatch, flag):
    payload = _edit_payload(keep_container_layer=flag)
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    assert _docker(ssh.commands, "commit") == []
    assert _started_image(svc) == payload.docker_image


@pytest.mark.parametrize(
    ("exit_status", "stderr", "reason"),
    [
        (1, "write /var/lib/docker/tmp: no space left on device", "no space left on device"),
        (124, "", "ran out of time"),
    ],
    ids=["disk_full", "timed_out"],
)
@pytest.mark.asyncio
async def test_a_failed_commit_refuses_the_recreate_and_keeps_the_parked_container(
    svc, monkeypatch, exit_status, stderr, reason
):
    payload = _edit_payload(keep_container_layer=True)
    ssh = _ssh_recording()
    _keep_layer_host(ssh, payload)
    answer = ssh.run.side_effect

    def _side(cmd, *args, **kwargs):
        if "/usr/bin/docker commit" in cmd:
            ssh.commands.append(cmd)
            return _ssh_result(exit_status=exit_status, stderr=stderr)
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock())
    name, parked = _pod_name(payload), _kept(payload)

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "keep_container_layer"
    assert reason in result.detail and "the pod was not recreated" in result.detail
    # never an empty start: no replacement, the parked container is never removed and gets the pod's name back
    svc._run_rental_docker_create_with_port_retry.assert_not_awaited()
    assert _docker(ssh.commands, "rm -fv id-") == []
    assert f"/usr/bin/docker rename {parked} {name}" in ssh.commands


@pytest.mark.asyncio
async def test_a_failed_run_after_the_commit_removes_the_commit_and_keeps_the_parked_container(svc, monkeypatch):
    # review: the parked container comes back with its own layer, so the commit would be a second copy of it on disk
    payload = _edit_payload(keep_container_layer=True)
    ssh = _ssh_recording()
    _keep_layer_host(ssh, payload)
    answer = ssh.run.side_effect

    def _side(cmd, *args, **kwargs):
        if "/usr/bin/docker commit" in cmd:
            ssh.commands.append(cmd)
            return _ssh_result(stdout="sha256:fresh\n")
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock())
    monkeypatch.setattr(svc, "_run_rental_docker_create_with_port_retry", AsyncMock(side_effect=RuntimeError("no GPU")))
    name, parked = _pod_name(payload), _kept(payload)

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "docker_run"
    removed = "/usr/bin/docker image rm sha256:fresh 2>/dev/null || true"
    assert removed in ssh.commands
    assert ssh.commands.index(removed) < ssh.commands.index(f"/usr/bin/docker rename {parked} {name}")


async def _refused(svc, monkeypatch, payload, ssh):
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock())
    name, parked = _pod_name(payload), _kept(payload)
    result = await _run(svc, payload)
    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "keep_container_layer"
    assert "the pod was not recreated" in result.detail
    # nothing committed, no replacement, the parked container gets the pod's name back
    assert _docker(ssh.commands, "commit") == []
    svc._run_rental_docker_create_with_port_retry.assert_not_awaited()
    assert f"/usr/bin/docker rename {parked} {name}" in ssh.commands
    return result


@pytest.mark.parametrize(
    ("labelled", "run_image"),
    [("other/image:1", "lium-flattened:abc"), ("", "other/image:1"), ("", "lium-pod-layer-x")],
    ids=["labelled_with_another_image", "unlabelled_from_another_image", "unlabelled_from_a_commit"],
)
@pytest.mark.asyncio
async def test_a_recreate_asking_another_image_never_starts_from_the_parked_layer(svc, monkeypatch, labelled, run_image):
    # review: the snapshot of the old image with the env, entrypoint and command of the new one
    payload = _edit_payload(keep_container_layer=True)
    ssh = _ssh_recording()
    _keep_layer_host(ssh, payload, labelled=labelled, run_image=run_image)

    result = await _refused(svc, monkeypatch, payload, ssh)

    assert "another image" in result.detail


@pytest.mark.parametrize(("labelled", "run_image"), [(None, "lium-flattened:abc"), ("", None)], ids=["flattened", "unlabelled"])
@pytest.mark.asyncio
async def test_the_requested_image_is_read_from_the_label_else_from_the_image_it_runs(svc, monkeypatch, labelled, run_image):
    # a flattened sysbox pod runs from lium-flattened:<id>, a recommitted one from its layer image: the label decides;
    # a container from before the label ran from the requested tag itself
    payload = _edit_payload(keep_container_layer=True)
    ssh = _ssh_recording()
    _keep_layer_host(ssh, payload, labelled=labelled, run_image=run_image or payload.docker_image)
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    assert len(_docker(ssh.commands, "commit")) == 1


@pytest.mark.asyncio
async def test_every_pod_container_is_labelled_with_the_requested_image(svc, monkeypatch):
    payload = _edit_payload(keep_container_layer=True)
    ssh = _ssh_recording()
    _keep_layer_host(ssh, payload)
    _patch_happy(svc, monkeypatch, ssh)

    await _run(svc, payload)

    spec = svc._run_rental_docker_create_with_port_retry.await_args.kwargs["run_spec"]
    assert spec.labels["io.lium.request_image"] == payload.docker_image


@pytest.mark.asyncio
async def test_no_commit_without_room_for_it_beside_the_neighbours_grants(svc, monkeypatch):
    # review: no free-space check before the commit; a neighbour may still write 10 GiB of its 30 GiB cap
    payload = _edit_payload(keep_container_layer=True)
    ssh = _ssh_recording()
    _keep_layer_host(ssh, payload, written=4 * GIB, free=13 * GIB)
    answer = ssh.run.side_effect

    def _side(cmd, *args, **kwargs):
        if "xargs -r /usr/bin/docker inspect --size" in cmd:
            ssh.commands.append(cmd)
            return _ssh_result(stdout=f"/pod_neighbour 30G {20 * GIB} \n")
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side

    result = await _refused(svc, monkeypatch, payload, ssh)

    assert "bytes free" in result.detail


@pytest.mark.asyncio
async def test_the_replacement_layer_quota_leaves_out_what_the_pods_commits_hold(svc, monkeypatch):
    # review: the committed layer sits in the image outside --storage-opt, so each recreate could add a full quota
    payload = _edit_payload(keep_container_layer=True, storage_limit_gb=20)
    ssh = _ssh_recording()
    # this commit 3 GiB over an earlier one of 1 GiB; the base image's own layer is not the renter's
    _keep_layer_host(ssh, payload, history=f"lium-pod-layer|{3 * GIB}\nlium-pod-layer|{GIB}\n|{7 * GIB}\n")
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    assert _storage_limit_gb(svc) == 20 - 4


@pytest.mark.asyncio
async def test_the_create_lock_is_kept_alive_through_the_commit(svc, monkeypatch):
    # review: the 360 s create lock lapsed during a commit of up to 900 s, before the destructive steps
    monkeypatch.setattr(redis_service_module, "EXECUTOR_CREATE_LOCK_TIMEOUT", 0.03)
    lock = Mock(reacquire=AsyncMock())
    payload = _edit_payload(keep_container_layer=True)
    ssh = _ssh_recording()
    _keep_layer_host(ssh, payload)
    answer = ssh.run.side_effect

    async def _slow_commit(cmd, *args, **kwargs):
        if "/usr/bin/docker commit" in cmd:
            ssh.commands.append(cmd)
            await asyncio.sleep(0.05)
            return _ssh_result(stdout="sha256:new\n")
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _slow_commit
    _patch_happy(svc, monkeypatch, ssh)
    token = redis_service_module.held_create_lock.set(lock)
    try:
        result = await _run(svc, payload)
    finally:
        redis_service_module.held_create_lock.reset(token)

    assert isinstance(result, ContainerCreated)
    # renewed during the commit, and once more when it ended
    assert lock.reacquire.await_count >= 3
