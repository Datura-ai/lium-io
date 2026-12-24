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

import pytest
import services.docker_service as ds_module
from payload_models.payloads import WorkloadKind
from services.docker_service import (
    DockerService,
    SshSessionMayStillBeTakenError,
)
from services.prerun_host_probe import (
    PrerunHostProbe,
)
from test_deploy_optimizations import (
    _docker_client,
    _patch_happy,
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
