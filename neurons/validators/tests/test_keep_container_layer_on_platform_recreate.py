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
from payload_models.payloads import ContainerCreated, FailedContainerErrorCodes, FailedContainerRequest
from test_dah2740_edit_park_then_swap import (  # noqa: F401 — _parked_at is the autouse fixed park time
    _answer_parked_gpus,
    _docker,
    _edit_payload,
    _gpu_request,
    _kept,
    _parked_at,
    _pod_name,
    _run,
    _ssh_recording,
)
from test_deploy_optimizations import _patch_happy, _ssh_result

from helpers import no_host_start_lock, shared_pod_start_stop_lock
from services import docker_service as docker_service_module
from services import redis_service as redis_service_module
from services.docker_service import DockerService, _neighbours_unwritten_bytes, _read_writable_layers

GIB = 1024**3


def _keep_layer_host(ssh, payload, *, labelled=None, run_image="lium-flattened:abc", written=4 * GIB, free=100 * GIB,
                     earlier="", layer_pod=None, cards="GPU-test,", driver="overlay2", layers="", layers_exit=0,
                     layers_stderr=""):
    """The host's answers to the checks before the commit: the parked container's request-image label, the image it
    runs from, its written bytes, the bytes its image's commits hold (label), the pod its image's commit is labelled
    with (this pod by default) and its cards; the node's storage driver, its containers' layers and its free disk."""
    answer = ssh.run.side_effect

    def _side(cmd, *args, **kwargs):
        if cmd.startswith("/usr/bin/docker inspect --size -f"):
            ssh.commands.append(cmd)
            label = payload.docker_image if labelled is None else labelled
            pod = payload.pod_id if layer_pod is None else layer_pod
            return _ssh_result(stdout=f"{label}|{run_image}|{written}|{earlier}|{pod}|{cards}\n")
        if cmd.startswith("ids=$(/usr/bin/docker ps -aq)"):
            ssh.commands.append(cmd)
            return _ssh_result(stdout=layers, exit_status=layers_exit, stderr=layers_stderr)
        if cmd == "/usr/bin/docker info --format '{{.Driver}}'":
            ssh.commands.append(cmd)
            return _ssh_result(stdout=f"{driver}\n")
        if "df -P -B1" in cmd:
            ssh.commands.append(cmd)
            return _ssh_result(stdout=f"Filesystem 1-blocks Used Available Capacity Mounted\n/dev/x 1 1 {free} 1% /hostfs\n")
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
    payload = _edit_payload(keep_container_layer=True, storage_limit_gb=20)
    ssh = _ssh_recording()
    _keep_layer_host(ssh, payload)
    _patch_happy(svc, monkeypatch, ssh)
    name, parked = _pod_name(payload), _kept(payload)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    layer = f"lium-pod-layer-{payload.pod_id}"
    commit = (
        f"/usr/bin/docker commit -m lium-pod-layer --change 'LABEL lium.pod-layer={payload.pod_id}' "
        f"--change 'LABEL lium.pod-layer-bytes={4 * GIB}' id-{name} {layer}"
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
    payload = _edit_payload(keep_container_layer=True, storage_limit_gb=20)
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
    payload = _edit_payload(keep_container_layer=True, storage_limit_gb=20)
    ssh = _ssh_recording()
    _keep_layer_host(ssh, payload, labelled=labelled, run_image=run_image or payload.docker_image)
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    assert len(_docker(ssh.commands, "commit")) == 1


@pytest.mark.asyncio
async def test_every_pod_container_is_labelled_with_the_requested_image(svc, monkeypatch):
    payload = _edit_payload(keep_container_layer=True, storage_limit_gb=20)
    ssh = _ssh_recording()
    _keep_layer_host(ssh, payload)
    _patch_happy(svc, monkeypatch, ssh)

    await _run(svc, payload)

    spec = svc._run_rental_docker_create_with_port_retry.await_args.kwargs["run_spec"]
    assert spec.labels["io.lium.request_image"] == payload.docker_image


@pytest.mark.asyncio
async def test_no_commit_without_room_for_it_beside_the_neighbours_grants(svc, monkeypatch):
    # review: no free-space check before the commit; a neighbour may still write 10 GiB of its 30 GiB cap
    payload = _edit_payload(keep_container_layer=True, storage_limit_gb=20)
    ssh = _ssh_recording()
    _keep_layer_host(ssh, payload, written=4 * GIB, free=13 * GIB, layers=f"/pod_neighbour n1 true no 30G {20 * GIB} \n")

    result = await _refused(svc, monkeypatch, payload, ssh)

    assert "bytes free" in result.detail


@pytest.mark.asyncio
async def test_commit_without_layer_quotas_counts_only_the_commit_beside_another_pod(svc, monkeypatch):
    payload = _edit_payload(keep_container_layer=True, storage_limit_gb=None)
    ssh = _ssh_recording()
    _keep_layer_host(ssh, payload, written=4 * GIB, free=13 * GIB, layers=f"/pod_neighbour n1 true no - {20 * GIB} \n")
    _patch_happy(svc, monkeypatch, ssh)
    await _run(svc, payload)
    assert any("/usr/bin/docker commit" in cmd for cmd in ssh.commands)
    svc._run_rental_docker_create_with_port_retry.assert_awaited_once()


def test_the_pods_parked_container_and_kept_copies_are_not_counted_as_neighbours():
    # review (2708, 11 Dec): the parked kept_unmounted_<pod>_<ts> and an older kept copy added their unused cap again
    pod = "pod_abc"
    listing = (
        f"/{pod} c1 true no 200G {10 * GIB} \n"
        f"/kept_unmounted_abc_1700000123 c2 false no 200G {10 * GIB} \n"
        f"/kept_unmounted_abc_1690000000 c3 false no 200G {GIB} \n"
        f"/kept_unmounted_abcd_1690000000 c4 false no 50G {GIB} \n"
        f"/pod_b c5 true no 100G {60 * GIB} \n"
    )

    # another pod whose id starts the same is a neighbour; only pod_b and that one's unwritten caps count
    assert _neighbours_unwritten_bytes(listing, pod) == 40 * GIB + 49 * GIB


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["Error: No such object: 0123abcd", "error: no such object: 0123abcd"])
async def test_a_container_gone_between_the_listing_and_the_inspect_does_not_fail_the_read(missing):
    # review: `ps -aq | xargs inspect` exited 123 when the park's own background rm removed a container meanwhile
    ssh = _ssh_recording()
    answer = ssh.run.side_effect

    def _side(cmd, *args, **kwargs):
        if cmd.startswith("ids=$(/usr/bin/docker ps -aq)"):
            return _ssh_result(stdout="/pod_b 100G 5 \n", exit_status=1, stderr=missing + "\n")
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side
    assert await _read_writable_layers(ssh) == "/pod_b 100G 5 \n"

    def _down(cmd, *args, **kwargs):
        if cmd.startswith("ids=$(/usr/bin/docker ps -aq)"):
            return _ssh_result(exit_status=1, stderr="Cannot connect to the Docker daemon at unix:///var/run/docker.sock\n")
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _down
    with pytest.raises(Exception, match="Cannot connect"):
        await _read_writable_layers(ssh)


@pytest.mark.asyncio
async def test_on_the_containerd_store_the_commit_needs_room_for_twice_its_bytes(svc, monkeypatch):
    # review: a commit there writes a blob and a snapshot; the check counted it once
    monkeypatch.setattr(docker_service_module, "containerd_store_refusal", AsyncMock(return_value=None))
    payload = _edit_payload(keep_container_layer=True)
    ssh = _ssh_recording()
    _keep_layer_host(ssh, payload, written=4 * GIB, free=6 * GIB, driver="overlayfs")

    result = await _refused(svc, monkeypatch, payload, ssh)

    assert f"need {8 * GIB}" in result.detail


@pytest.mark.asyncio
async def test_no_commit_where_the_containerd_root_is_not_measured(svc, monkeypatch):
    monkeypatch.setattr(
        docker_service_module, "containerd_store_refusal", AsyncMock(return_value="containerd root is not on Docker's disk")
    )
    payload = _edit_payload(keep_container_layer=True)
    ssh = _ssh_recording()
    _keep_layer_host(ssh, payload, driver="overlayfs")

    result = await _refused(svc, monkeypatch, payload, ssh)

    assert "containerd root is not on Docker's disk" in result.detail


def _commit_times_out(ssh):
    answer = ssh.run.side_effect

    def _side(cmd, *args, **kwargs):
        if "/usr/bin/docker commit" in cmd:
            ssh.commands.append(cmd)
            return _ssh_result(exit_status=124)
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side


@pytest.mark.parametrize("refusal", ["disk_too_small", "commit_timed_out"])
@pytest.mark.parametrize("after_undo", ["down", "running", "paused", "unreadable"])
@pytest.mark.asyncio
async def test_a_refused_commit_on_a_card_move_fails_the_recreate_and_keeps_the_parked_container_stopped(
    svc, monkeypatch, refusal, after_undo
):
    # review (scenario 2): a clean start on the new cards came back without the renter's files
    payload = _edit_payload(keep_container_layer=True)
    ssh = _ssh_recording(after_undo=after_undo)
    _keep_layer_host(ssh, payload, free=GIB if refusal == "disk_too_small" else 100 * GIB, cards="GPU-old,")
    if refusal == "commit_timed_out":
        _commit_times_out(ssh)
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock())
    name, parked = _pod_name(payload), _kept(payload)

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "keep_container_layer"
    expected = FailedContainerErrorCodes.PodDownNotHostFault if after_undo == "down" else FailedContainerErrorCodes.UnknownError
    assert result.error_code == expected
    # no clean replacement; the parked container gets the pod's name back with its layer, stopped (its cards are gone)
    svc._run_rental_docker_create_with_port_retry.assert_not_awaited()
    assert _docker(ssh.commands, "rm -fv id-") == []
    assert f"/usr/bin/docker rename {parked} {name}" in ssh.commands
    assert f"/usr/bin/docker start {name}" not in ssh.commands
    svc._bring_up_existing_container.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_replacement_layer_quota_leaves_out_what_the_pods_commits_hold(svc, monkeypatch):
    # review: the committed layer sits in the image outside --storage-opt, so each recreate could add a full quota
    payload = _edit_payload(keep_container_layer=True, storage_limit_gb=20)
    ssh = _ssh_recording()
    # this commit 3 GiB over earlier ones of 1 GiB, carried on the image's label (also through a flatten's copy)
    _keep_layer_host(ssh, payload, written=3 * GIB, earlier=str(GIB))
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    assert _storage_limit_gb(svc) == 20 - 4
    assert f"--change 'LABEL lium.pod-layer-bytes={4 * GIB}'" in _docker(ssh.commands, "commit")[0]


@pytest.mark.asyncio
async def test_the_bytes_label_counts_only_on_the_pods_own_commit(svc, monkeypatch):
    # review: the parked container's labels include the requested image's own
    payload = _edit_payload(keep_container_layer=True, storage_limit_gb=20)
    ssh = _ssh_recording()
    _keep_layer_host(ssh, payload, written=GIB, earlier=str(19 * GIB), layer_pod="")
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    assert _started_image(svc) == f"lium-pod-layer-{payload.pod_id}"
    assert _storage_limit_gb(svc) == 20 - 1
    assert f"--change 'LABEL lium.pod-layer-bytes={GIB}'" in _docker(ssh.commands, "commit")[0]


@pytest.mark.parametrize("earlier", ["-5000000000000", "4GB", "1e9"])
@pytest.mark.asyncio
async def test_a_bytes_label_that_is_not_a_byte_count_refuses_the_commit_and_keeps_the_parked_container(
    svc, monkeypatch, earlier
):
    # review: the label is read before the quota is cut; a bad one never reaches the quota or a clean start
    payload = _edit_payload(keep_container_layer=True, storage_limit_gb=20)
    ssh = _ssh_recording()
    _keep_layer_host(ssh, payload, earlier=earlier, cards="GPU-old,")
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock())
    name, parked = _pod_name(payload), _kept(payload)

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "keep_container_layer"
    assert _docker(ssh.commands, "commit") == []
    svc._run_rental_docker_create_with_port_retry.assert_not_awaited()
    assert f"/usr/bin/docker rename {parked} {name}" in ssh.commands


@pytest.mark.asyncio
async def test_a_pod_whose_commits_fill_its_layer_quota_refuses_the_recreate_and_keeps_the_parked_container(
    svc, monkeypatch
):
    # review: a pod that died of a full layer got a 1 MiB quota and could not come back; an empty start beside a kept
    # copy lost that copy at the next park, so it is refused like the other keep-layer refusals
    payload = _edit_payload(keep_container_layer=True, storage_limit_gb=20)
    ssh = _ssh_recording()
    _keep_layer_host(ssh, payload, written=GIB, earlier=str(19 * GIB))
    answer = ssh.run.side_effect

    def _side(cmd, *args, **kwargs):
        if "/usr/bin/docker commit" in cmd:
            ssh.commands.append(cmd)
            return _ssh_result(stdout="sha256:full\n")
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock())
    name, parked = _pod_name(payload), _kept(payload)

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "keep_container_layer"
    assert "the pod was not recreated" in result.detail
    svc._run_rental_docker_create_with_port_retry.assert_not_awaited()
    assert f"/usr/bin/docker rm -fv id-{name}" not in ssh.commands
    assert "/usr/bin/docker image rm sha256:full 2>/dev/null || true" in ssh.commands
    assert f"/usr/bin/docker rename {parked} {name}" in ssh.commands


@pytest.mark.asyncio
async def test_after_a_fresh_start_the_pods_commits_no_container_uses_are_removed(svc, monkeypatch):
    # review: after the renter's own reboot the commit chain stayed on disk, outside every quota
    payload = _edit_payload(keep_container_layer=False)
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    removal = [c for c in _docker(ssh.commands, "image rm") if f"label=lium.pod-layer={payload.pod_id}" in c]
    assert removal == [
        "/usr/bin/docker image rm $(/usr/bin/docker image ls -a -q --no-trunc --filter "
        f"label=lium.pod-layer={payload.pod_id}) 2>/dev/null || true"
    ]
    # after the parked container went, which may have run from one of them
    assert ssh.commands.index(removal[0]) > ssh.commands.index(f"/usr/bin/docker rm -fv id-{_pod_name(payload)}")


@pytest.mark.asyncio
async def test_the_create_lock_is_kept_alive_through_the_commit(svc, monkeypatch):
    # review: the 360 s create lock lapsed during a commit of up to 900 s, before the destructive steps
    monkeypatch.setattr(redis_service_module, "EXECUTOR_CREATE_LOCK_TIMEOUT", 0.03)
    lock = Mock(reacquire=AsyncMock())
    payload = _edit_payload(keep_container_layer=True, storage_limit_gb=20)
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


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [None, 30])
async def test_commit_times_only_the_size_reads_it_runs(svc, monkeypatch, limit):
    payload = _edit_payload(keep_container_layer=True, storage_limit_gb=limit)
    ssh = _ssh_recording()
    _keep_layer_host(ssh, payload)
    _patch_happy(svc, monkeypatch, ssh)
    extra = Mock(wraps=docker_service_module.get_extra_info)
    monkeypatch.setattr(docker_service_module, "get_extra_info", extra)

    await _run(svc, payload)

    reads = [call.args[0] for call in extra.call_args_list if call.args and "size_read_seconds" in call.args[0]]
    expected = ["parked"] if limit is None else ["parked", "all_containers"]
    assert [read["size_read"] for read in reads] == expected
    assert all(read["size_read_seconds"] >= 0 for read in reads)


@pytest.mark.asyncio
@pytest.mark.parametrize("custom", [True, False], ids=["custom", "flattened"])
@pytest.mark.parametrize("same", [True, False], ids=["same", "changed"])
async def test_unlabelled_recreate_requires_the_original_image_id(svc, monkeypatch, custom, same):
    payload = _edit_payload(keep_container_layer=True, storage_limit_gb=20)
    old_id = "a" * 64
    run_image = f"lium-flattened:{old_id}"
    if custom:
        payload.dockerfile_content = "FROM scratch"
        payload.docker_image = run_image = svc._custom_build_image_tag(payload.pod_id)
        monkeypatch.setattr(svc, "_custom_build_image", AsyncMock(return_value=(True, None, None)))
    ssh = _ssh_recording()
    _keep_layer_host(ssh, payload, labelled="", run_image=run_image, cards="GPU-old,")
    answer = ssh.run.side_effect

    def inspect(cmd, *args, **kwargs):
        if cmd.startswith("/usr/bin/docker image inspect -f '{{.Id}}' -- "):
            assert cmd.endswith(payload.docker_image)
            return _ssh_result(stdout="sha256:" + (old_id if same else "b" * 64))
        if cmd.startswith("/usr/bin/docker container inspect -f '{{.Image}}' -- "):
            return _ssh_result(stdout="sha256:" + old_id)
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = inspect
    if not same:
        result = await _refused(svc, monkeypatch, payload, ssh)
        assert "another image" in result.detail
        return
    _patch_happy(svc, monkeypatch, ssh)
    assert isinstance(await _run(svc, payload), ContainerCreated)
    assert len(_docker(ssh.commands, "commit")) == 1
    spec = svc._run_rental_docker_create_with_port_retry.await_args.kwargs["run_spec"]
    assert spec.labels["io.lium.request_image"] == docker_service_module._request_image_label(payload)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["dockerfile", "context", "legacy", "same"])
async def test_custom_build_recreate_checks_build_inputs_not_just_the_pod_tag(svc, monkeypatch, change):
    payload = _edit_payload(keep_container_layer=True, storage_limit_gb=20, dockerfile_content="FROM scratch", build_context_sha256="a" * 64)
    payload.docker_image = svc._custom_build_image_tag(payload.pod_id)
    monkeypatch.setattr(svc, "_custom_build_image", AsyncMock(return_value=(True, None, None)))
    old = payload.docker_image
    if change != "legacy":
        previous = payload.model_copy()
        if change == "dockerfile":
            previous.dockerfile_content = "FROM scratch\nENV VERSION=old"
        if change == "context":
            previous.build_context_sha256 = "b" * 64
        old = docker_service_module._request_image_label(previous)
    ssh = _ssh_recording()
    _keep_layer_host(ssh, payload, labelled=old)
    if change != "same":
        result = await _refused(svc, monkeypatch, payload, ssh)
        assert "another image" in result.detail
        return
    _patch_happy(svc, monkeypatch, ssh)
    assert isinstance(await _run(svc, payload), ContainerCreated)
    spec = svc._run_rental_docker_create_with_port_retry.await_args.kwargs["run_spec"]
    assert spec.labels["io.lium.request_image"] == old
    assert old != payload.docker_image and "FROM scratch" not in old


@pytest.mark.asyncio
async def test_delete_during_first_commit_removes_the_late_image(svc, monkeypatch):
    payload = _edit_payload(keep_container_layer=True)
    ssh = _ssh_recording()
    _keep_layer_host(ssh, payload)
    answer = ssh.run.side_effect
    creates = docker_service_module.inflight_creates
    key = docker_service_module.executor_key(payload)

    images = set()

    def cancel_during_commit(cmd, *args, **kwargs):
        if "/usr/bin/docker commit" in cmd:
            assert creates.cancel(payload.pod_id, key)
            images.add("sha256:late")
        if cmd.startswith("/usr/bin/docker image ls ") and f"label=lium.pod-layer={payload.pod_id}" in cmd:
            ssh.commands.append(cmd)
            return _ssh_result(stdout="\n".join(images))
        if cmd == "/usr/bin/docker image rm sha256:late":
            images.remove("sha256:late")
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = cancel_during_commit
    _patch_happy(svc, monkeypatch, ssh)
    with creates.track(payload.pod_id, key):
        result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "cancelled_by_delete"
    assert not images
    assert ssh.commands.index("/usr/bin/docker image rm sha256:late") > ssh.commands.index(_docker(ssh.commands, "commit")[0])

@pytest.mark.parametrize("assigned", ["GPU-old", "GPU-new"])
@pytest.mark.asyncio
async def test_size_timeout_restores_only_still_assigned_cards(svc, monkeypatch, assigned):
    payload = _edit_payload(keep_container_layer=True, gpu_uuids=[assigned])
    ssh = _ssh_recording(after_undo="down")
    _answer_parked_gpus(ssh, _gpu_request(["GPU-old"]), entries=2, host_rows=["GPU-old", "GPU-new"])
    answer = ssh.run.side_effect

    def timeout_size(cmd, *args, **kwargs):
        if cmd.startswith("/usr/bin/docker inspect --size"):
            return _ssh_result(exit_status=124)
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = timeout_size
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock())
    result = await _run(svc, payload)
    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "keep_container_layer"
    svc._run_rental_docker_create_with_port_retry.assert_not_awaited()
    assert f"/usr/bin/docker rename {_kept(payload)} {_pod_name(payload)}" in ssh.commands
    assert not _docker(ssh.commands, "rm -fv id-")
    assert svc._bring_up_existing_container.await_count == int(assigned == "GPU-old")


@pytest.mark.parametrize("after_undo", ["down", "running", "paused", "unreadable"])
@pytest.mark.asyncio
async def test_card_move_run_failure_after_commit_reports_observed_state(svc, monkeypatch, after_undo):
    payload = _edit_payload(keep_container_layer=True, storage_limit_gb=20)
    ssh = _ssh_recording(after_undo=after_undo)
    _keep_layer_host(ssh, payload, cards="GPU-old,")
    _patch_happy(svc, monkeypatch, ssh)
    svc._run_rental_docker_create_with_port_retry.side_effect = RuntimeError("replacement run failed")

    result = await _run(svc, payload)

    assert _docker(ssh.commands, "commit")
    svc._run_rental_docker_create_with_port_retry.assert_awaited()
    assert isinstance(result, FailedContainerRequest)
    expected = FailedContainerErrorCodes.PodDownNotHostFault if after_undo == "down" else FailedContainerErrorCodes.UnknownError
    assert result.error_code == expected


@pytest.mark.asyncio
async def test_missing_replacement_gpu_after_commit_still_holds_host(svc, monkeypatch):
    from services.nvidia_devices import MissingRentedGpuError

    payload = _edit_payload(keep_container_layer=True, storage_limit_gb=20)
    ssh = _ssh_recording(after_undo="down")
    _keep_layer_host(ssh, payload, cards="GPU-old,")
    _patch_happy(svc, monkeypatch, ssh)
    error = MissingRentedGpuError(requested_uuids=payload.gpu_uuids, visible_uuids=[], missing_uuids=payload.gpu_uuids)
    monkeypatch.setattr(docker_service_module, "build_gpu_docker_config_for_executor", AsyncMock(side_effect=error))

    result = await _run(svc, payload)

    assert _docker(ssh.commands, "commit")
    assert result.failure_step == "gpu_flags"
    assert result.error_code == FailedContainerErrorCodes.UnknownError
    key = f"{redis_service_module.RENTAL_PROBE_FAILED_PREFIX}:{payload.executor_id}"
    assert sum(c.args[0] == key for c in svc.redis_service.set.await_args_list) == 1
