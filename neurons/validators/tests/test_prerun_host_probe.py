"""DAH-3257 — rental pre-run host probe (always on; the flag is removed).

Before `docker run`, a rent read eight host listings over eight serial SSH commands (containers,
volumes, mounted volumes, volume names again, GPU minor map, shared device nodes, nvidia-smi power
state, the image's encryption label). Now one probe command returns them all; every
consumer reads its section and keeps its removals / writes as they are. Covered here:

- the probe command carries every section and the exact per-command texts (`HOST_PROC_GPU_INFO_CMD`,
  `POWER_STATE_CMD`, the shared-node loop, the label inspect); `with_power=False` has no nvidia-smi;
- the parser: every section, a failed section → None, a missing `_RC` / an untagged line / an
  unknown tag → raise, the label's whole-stdout semantics;
- the command and the parser together through `sh -c` with a docker stub (containers, volumes,
  mounts, label; nvidia-smi absent → power None);
- `probe_prerun_host` is never fatal (SSH error or garbage → None);
- each consumer with a probe runs no listing command and produces the same result / the same
  removal commands as the per-command path for the same host facts; a failed section falls back;
- `create_container`: one probe handed to every consumer; the
  docker listings are withdrawn after a removal; the last-resort power raise never reads the probe;
- a customer create that removed only a filler, cleanly, keeps the probe's listings and relists
  nothing, but sizes the volume on a fresh volume probe; any other removal, a survivor or a
  failed rm relists as before;
- that removal and its confirmation are the create's one host command besides the probes; a
  removal that times out fails the create at the cleanup step;
- a customer create removes its fillers as soon as the SSH session is up, beside the image
  inspect and the probes; the cleanup step awaits that removal, never removes those fillers again,
  and everything after it (power restore, cache reclaim, docker run) still waits for it.
"""
import asyncio
from unittest.mock import AsyncMock, Mock

import asyncssh
import pytest
import services.docker_service as ds_module
from payload_models.payloads import WorkloadKind
from services.docker_service import (
    DockerService,
    SshSessionMayStillBeTakenError,
)
from services.prerun_host_probe import (
    DOCKER_PS_ALL_NAMES_IDS_CMD,
    PrerunHostProbe,
    ProbedVolume,
)
from test_deploy_optimizations import (
    _docker_client,
    _patch_happy,
    _ssh_result,
)
from test_deploy_optimizations import (
    _payload as _deploy_payload,
)
from test_deploy_optimizations import (
    _run as _run_create_container,
)
from test_deploy_optimizations import (
    _ssh_client as _deploy_ssh_client,
)


def _probe(**over) -> PrerunHostProbe:
    base = dict(
        container_names=(),
        volumes=(),
        mounted_volume_names=(),
        gpu_minor_map_stdout="",
        gpu_device_nodes=(),
        shared_nodes=(),
        shared_nodes_whole_host_only=(),
        power_state_stdout="",
        image_label_value="",
        port_check_container_names=(),
    )
    base.update(over)
    return PrerunHostProbe(**base)


def _wire(svc, monkeypatch, ssh_client, *, probe_result):
    _patch_happy(svc, monkeypatch, ssh_client)
    monkeypatch.setattr(svc, "probe_prerun_host", AsyncMock(return_value=probe_result))
    monkeypatch.setattr(svc, "clean_existing_containers", AsyncMock(return_value=[]))
    monkeypatch.setattr(svc, "clean_stale_vloopback_volumes", AsyncMock(return_value=[]))
    monkeypatch.setattr(svc, "sweep_stale_cache_volumes", AsyncMock(return_value=[]))
    monkeypatch.setattr(svc, "select_affordable_cache_volumes", AsyncMock(return_value=[]))
    monkeypatch.setattr(svc, "reclaim_dphn_cache_for_rental", AsyncMock())
    monkeypatch.setattr(svc, "_image_has_encrypted_volume_label", AsyncMock(return_value=False))
    monkeypatch.setattr(
        "services.docker_service.restore_tracked_gpu_power_limits", AsyncMock(return_value=0)
    )
    monkeypatch.setattr(
        "services.docker_service.restore_all_host_gpu_power_limits", AsyncMock(return_value=0)
    )
    monkeypatch.setattr(
        "services.docker_service.raise_low_power_limits_to_default", AsyncMock(return_value=0)
    )
    monkeypatch.setattr(svc, "add_ssh_public_keys_with_rental_docker", AsyncMock())
    monkeypatch.setattr(
        svc, "add_environment_variables_with_rental_docker", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(svc, "_run_inspector_collector_lifecycle", AsyncMock())


def _wire_early_probes(svc, monkeypatch, *, image_present: bool) -> list[int]:
    """Both probes on; returns how many host probes had started when the image inspect answered."""
    _wire(svc, monkeypatch, _deploy_ssh_client(inspect_exit=0 if image_present else 1), probe_result=_probe())
    monkeypatch.setattr(svc, "probe_volume_host", AsyncMock(return_value=None))
    monkeypatch.setattr(svc, "reclaim_dphn_cache_for_rental", AsyncMock(return_value=False))
    docker_client = _docker_client(svc)
    inspect_image = docker_client.local_image_repo_digests
    host_probes_started_at_inspect: list[int] = []

    async def slow_inspect(*, image):
        await asyncio.sleep(0.01)
        host_probes_started_at_inspect.append(svc.probe_prerun_host.await_count)
        return await inspect_image(image=image)

    docker_client.local_image_repo_digests = slow_inspect
    return host_probes_started_at_inspect


@pytest.fixture
def svc_fixture():
    return DockerService(
        ssh_service=Mock(),
        redis_service=Mock(get_rented_machine=AsyncMock(return_value=None), rented_machines_synced=AsyncMock(return_value=True)),
        attestation_service=Mock(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("gpu_answers", [False, True])
async def test_a_gpu_the_probe_could_not_read_is_asked_again_before_the_pull(svc_fixture, monkeypatch, gpu_answers):
    svc = svc_fixture
    _wire_early_probes(svc, monkeypatch, image_present=False)
    svc.probe_prerun_host.return_value = _probe(power_state_stdout=None)
    live_read = AsyncMock(side_effect=None if gpu_answers else RuntimeError("Unable to determine the device handle"))
    monkeypatch.setattr(ds_module, "_query_power_state", live_read)

    result = await _run_create_container(svc, _deploy_payload())

    live_read.assert_awaited_once()
    if gpu_answers:
        assert type(result).__name__ == "ContainerCreated", getattr(result, "msg", "")
    else:
        assert result.failure_step == "gpu_power_restore"
        svc.probe_prerun_host.assert_awaited_once()  # a pull runs the probe a second time


@pytest.mark.asyncio
async def test_a_filler_create_goes_on_when_the_probe_could_not_read_the_gpu(svc_fixture, monkeypatch):
    svc = svc_fixture
    _wire_early_probes(svc, monkeypatch, image_present=False)
    svc.probe_prerun_host.return_value = _probe(power_state_stdout=None)
    live_read = AsyncMock(side_effect=RuntimeError("Unable to determine the device handle"))
    monkeypatch.setattr(ds_module, "_query_power_state", live_read)

    result = await _run_create_container(svc, _deploy_payload(workload_kind=WorkloadKind.FILLER))

    assert type(result).__name__ == "ContainerCreated", getattr(result, "msg", "")
    live_read.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_probe_that_keeps_the_session_before_a_pull_fails_at_the_probe_step(svc_fixture, monkeypatch):
    svc = svc_fixture
    _wire_early_probes(svc, monkeypatch, image_present=False)
    svc.probe_prerun_host.side_effect = SshSessionMayStillBeTakenError("close not confirmed")
    live_read = AsyncMock()
    monkeypatch.setattr(ds_module, "_query_power_state", live_read)

    result = await _run_create_container(svc, _deploy_payload())

    assert result.failure_step == "prerun_host_probe"
    live_read.assert_not_awaited()


def _wire_customer_create_over_the_host(
    svc,
    monkeypatch,
    *,
    probe: PrerunHostProbe,
    docker_rm_exit: int = 0,
    ps_after_rm: str = "",
    docker_rm_raises: Exception | None = None,
    listing_after_rm_exit: int = 0,
    docker_rm_seconds: float = 0,
    containers_on_host: tuple[str, ...] | None = None,
    container_ids: dict[str, str] | None = None,
    listings_that_answer: int | None = None,
    image_present: bool = True,
) -> AsyncMock:
    """Both early probes on; the cleanup, the sweeps and the port-check wait are the real
    ones over a stub SSH client, so every listing they run is a command on it. The host lists the
    probe's containers until the first rm, then ``ps_after_rm``."""
    ssh_client = _deploy_ssh_client(inspect_exit=0 if image_present else 1)
    answer_as_the_deploy_host = ssh_client.run.side_effect
    names_on_host = list(probe.container_names or () if containers_on_host is None else containers_on_host)
    listings = 0

    async def answer(cmd, *args, **kwargs):
        nonlocal names_on_host, listings
        if "/usr/bin/docker rm -fv" in cmd:
            await asyncio.sleep(docker_rm_seconds)
            if docker_rm_raises is not None:
                raise docker_rm_raises
            names_on_host = ps_after_rm.split()
            # the removal command reports the rm's status and the names left after it
            names_after = "".join(f"NAME\t{name}\n" for name in names_on_host)
            return _ssh_result(stdout=f"RM\t{docker_rm_exit}\n{names_after}PS\t{listing_after_rm_exit}\n")
        if cmd == DOCKER_PS_ALL_NAMES_IDS_CMD:
            listings += 1
            if listings_that_answer is not None and listings > listings_that_answer:
                return _ssh_result(exit_status=1)
            ids = container_ids or {}
            return _ssh_result(stdout="".join(f"{name} {ids.get(name, '')}\n" for name in names_on_host))
        return answer_as_the_deploy_host(cmd, *args, **kwargs)

    ssh_client.run.side_effect = answer
    _wire(svc, monkeypatch, ssh_client, probe_result=probe)
    monkeypatch.setattr(svc, "probe_volume_host", AsyncMock(return_value=None))
    for real in (
        "clean_existing_containers",
        "clean_stale_vloopback_volumes",
        "reclaim_dphn_cache_for_rental",
        "wait_for_port_check_containers",
    ):
        monkeypatch.delattr(svc, real)
    return ssh_client


def _probe_with_containers(*names: str) -> PrerunHostProbe:
    # each container mounts its volume_<id>, a vloopback volume
    volume_names = [f"volume_{name.split('_', 1)[1]}" for name in names]
    return _probe(
        container_names=names,
        volumes=tuple(ProbedVolume(name=name, driver="vloopback:latest") for name in volume_names),
        mounted_volume_names=tuple(volume_names),
    )


_VOLUME_X_REMOVAL = "timeout -k 2 10 /usr/bin/docker volume rm volume_x"


@pytest.mark.asyncio
@pytest.mark.parametrize("volume_rm", ["removed", "in_use", "hangs", "connection_lost"])
async def test_a_killed_fillers_run_volume_is_removed_before_the_pod_volume_is_sized(svc_fixture, monkeypatch, volume_rm):
    """DAH-6249 (pod 71831887, 23 Dec): 1122 GB ordered, 799 GB given, because the provider job's 1000 GB run volume
    was removed only 25 s after the sizing. A volume that cannot be removed never fails or holds the create."""
    svc = svc_fixture
    monkeypatch.setattr(ds_module, "_OWN_SSH_CONNECTION_MARGIN_SEC", 0.05 - ds_module._KILLED_FILLER_VOLUME_RM_TIMEOUT_SECONDS)
    ssh_client = _wire_customer_create_over_the_host(svc, monkeypatch, probe=_probe_with_containers("filler_x"))
    host = ssh_client.run.side_effect
    events: list[str] = []

    async def run(cmd, *args, **kwargs):
        if cmd.startswith("/usr/bin/docker rm -fv"):
            events.append("filler removed")
        if cmd == _VOLUME_X_REMOVAL:
            events.append("volume removal")
            if volume_rm == "hangs":
                await asyncio.sleep(60)
            if volume_rm == "connection_lost":
                raise asyncssh.ConnectionLost("gone")
            return _ssh_result(stdout="volume_x\n" if volume_rm == "removed" else "")
        return await host(cmd, *args, **kwargs)

    async def size(**_kwargs):
        events.append("sized")
        return ds_module.VolumeSizingResult(123, 61, "fresh")

    ssh_client.run.side_effect = run
    monkeypatch.setattr(svc, "resolve_volume_sizing", AsyncMock(side_effect=size))

    result = await _run_create_container(
        svc, _deploy_payload(volume_limit_gb=123, storage_limit_gb=61, active_volume_names=["volume_x"])
    )

    assert type(result).__name__ == "ContainerCreated", getattr(result, "msg", "")
    assert events == ["filler removed", "volume removal", "sized"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("free_gb", "with_s3_volume", "volume_in_use_answers", "steps"),
    [
        (100, False, [True, False], ["volume rm", "filler gone", "volume rm"]),
        # dockerd still holds the volume just after the container left the listing
        (100, False, [True, True, False], ["volume rm", "filler gone", "volume rm", "volume rm"]),
        (133, False, [True], ["volume rm"]),  # 123 GB ordered + 10 GB headroom fit: no wait
        (133, True, [True, False], ["volume rm", "filler gone", "volume rm"]),  # its S3 cache disk does not
        (100, False, [False], ["volume rm"]),  # removed, or already gone: nothing to wait for
    ],
)
async def test_only_a_pod_short_of_disk_waits_for_a_filler_slow_to_exit(
    svc_fixture, monkeypatch, free_gb, with_s3_volume, volume_in_use_answers, steps
):
    """DAH-6249: a killed filler still exiting mounts its run volume, so the first rm is refused."""
    svc = svc_fixture
    done: list[str] = []
    answers = iter(volume_in_use_answers)

    async def remove_volumes(*_args) -> bool:
        done.append("volume rm")
        return next(answers)

    async def wait_for_filler(*_args) -> None:
        done.append("filler gone")

    monkeypatch.setattr(ds_module, "REMOVE_CONFIRM_VOLUME_RETRY_SECONDS", 0)
    monkeypatch.setattr(svc, "_remove_run_volumes_and_check_in_use", remove_volumes)
    monkeypatch.setattr(svc, "_wait_for_exiting_fillers_gone", wait_for_filler)
    monkeypatch.setattr(svc, "get_docker_root_dir", AsyncMock(return_value="/var/lib/docker"))
    monkeypatch.setattr(svc, "_get_fs_available_bytes", AsyncMock(return_value=free_gb * ds_module._FRESH_SIZING_GB_BYTES))
    payload = Mock(volume_limit_gb=123, external_volume_info=Mock() if with_s3_volume else None)

    await svc._free_killed_filler_run_volumes(AsyncMock(), payload, {}, ["filler_x"])

    assert done == steps


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stderr", "in_use"),
    [
        ("", False),
        ("Error response from daemon: get volume_x: no such volume", False),
        ("Error response from daemon: remove volume_x: volume is in use - [ab12]", True),
    ],
)
async def test_only_a_mounted_run_volume_counts_as_in_use(svc_fixture, stderr, in_use):
    ssh_client = AsyncMock()
    ssh_client.run.return_value = Mock(stdout="", stderr=stderr, exit_status=1 if stderr else 0)

    assert await svc_fixture._remove_run_volumes_and_check_in_use(ssh_client, {}, ["volume_x"]) is in_use


@pytest.mark.asyncio
@pytest.mark.parametrize(("gone", "listings"), [(True, 1), (False, 2)])
async def test_a_second_wait_for_fillers_already_gone_returns_at_once(svc_fixture, monkeypatch, gone, listings):
    svc = svc_fixture
    listing_once_gone = AsyncMock(return_value=((), {}) if gone else None)
    monkeypatch.setattr(svc, "_listing_once_gone", listing_once_gone)
    token = ds_module._exiting_fillers_of_create.set({"filler_x": 1.0})
    try:
        await svc._wait_for_exiting_fillers_gone(AsyncMock(), {})
        await svc._wait_for_exiting_fillers_gone(AsyncMock(), {})
    finally:
        ds_module._exiting_fillers_of_create.reset(token)

    assert listing_once_gone.await_count == listings
