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

from __future__ import annotations

import os
import stat
import subprocess
import asyncio
from unittest.mock import AsyncMock, Mock

import asyncssh
import pytest
from payload_models.payloads import WorkloadKind
from services.docker_service import (
    DOCKER_FILLER_VOLUME_LS_NAME_DRIVER_CMD,
    DockerService,
    _ENCRYPTED_VOLUME_IMAGE_LABEL,
    SshSessionMayStillBeTakenError,
    VolumeHostProbe,
    _remove_and_list_containers_command,
)
import services.docker_service as ds_module
from services.host_memory_guard import host_memory_guard_script
from services.image_flatten import flatten_wait_command
from services.nvidia_devices import (
    HOST_PROC_GPU_INFO_CMD,
    LINK_GPUS_CMD,
    SERVER_GPU_INFO_CMD,
    MissingRentedGpuError,
    build_gpu_docker_config_for_executor,
    shared_device_nodes_command,
)
from services.prerun_host_probe import (
    DOCKER_MOUNTED_VOLUME_NAMES_CMD,
    DOCKER_PS_ALL_NAMES_IDS_CMD,
    DOCKER_VOLUME_LS_NAME_DRIVER_CMD,
    IMAGE_CONFIG_MISSING,
    PrerunHostProbe,
    PrerunHostProbeParseError,
    ProbedVolume,
    image_label_command,
    parse_prerun_host_probe,
    port_check_containers_command,
    prerun_host_probe_command,
)
from test_deploy_optimizations import (
    _docker_client,
    _patch_happy,
    _payload as _deploy_payload,
    _run as _run_create_container,
    _ssh_client as _deploy_ssh_client,
    _ssh_result,
)

_IMAGE = "daturaai/pytorch:1.0.0"
_HOTKEY = "5HotkeyOfTheMiner"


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


def _tagged(tag: str, *lines: str, rc: int = 0) -> str:
    return "".join(f"{tag}\t{line}\n" for line in lines) + f"{tag}_RC\t{rc}\n"


def _stdout(
    *,
    ps: tuple[str, ...] = ("pod_a", "other"),
    ps_rc: int = 0,
    vol: tuple[str, ...] = ("volume_a vloopback:latest", "dphn_cache_x local"),
    vol_rc: int = 0,
    mnt: tuple[str, ...] = ("volume_a",),
    mnt_rc: int = 0,
    gpu_minor_map: tuple[str, ...] = ("GPU-1, 0", "GPU-2, 1"),
    gpu_minor_map_rc: int = 0,
    gpudev: tuple[str, ...] = ("/dev/nvidia0", "/dev/nvidia1"),
    shared: tuple[str, ...] = ("/dev/nvidiactl", "/dev/nvidia-uvm"),
    sharedw: tuple[str, ...] = ("/dev/infiniband/uverbs0", "/dev/nvidia-caps-imex-channels/channel0"),
    power: tuple[str, ...] | None = ("GPU-1, 300.00, 450.00, 100.00, 450.00",),
    power_rc: int = 0,
    label: tuple[str, ...] = ("1",),
    label_rc: int = 0,
    port_check: tuple[str, ...] = (),
    port_check_rc: int = 0,
) -> str:
    out = (
        _tagged("PS", *ps, rc=ps_rc)
        + _tagged("VOL", *vol, rc=vol_rc)
        + _tagged("MNT", *mnt, rc=mnt_rc)
        + _tagged("GPUMINORMAP", *gpu_minor_map, rc=gpu_minor_map_rc)
        + _tagged("GPUDEV", *gpudev)
        + _tagged("SHARED", *shared)
        + _tagged("SHAREDW", *sharedw)
    )
    if power is not None:
        out += _tagged("POWER", *power, rc=power_rc)
    out += _tagged("LABEL", *label, rc=label_rc)
    out += _tagged("PORTCHECK", *port_check, rc=port_check_rc)
    return out


@pytest.fixture
def docker_service():
    return DockerService(
        ssh_service=Mock(),
        redis_service=Mock(get_rented_machine=AsyncMock(return_value=None), rented_machines_synced=AsyncMock(return_value=True)),
        attestation_service=Mock(),
    )


def _ssh(*results):
    client = AsyncMock()
    client.run = AsyncMock(side_effect=list(results))
    return client


def _cmds(client) -> list[str]:
    # the DAH-4663 clock-lock safety net (`-rgc` before a create) is covered in test_gpu_clocks; these tests pin the probe order
    # SERVER_GPU_INFO_CMD runs beside the last steps (the NVENC library, test_docker_service)
    return [
        c.args[0] for c in client.run.await_args_list
        if c.args and " -rgc " not in c.args[0] and c.args[0] != SERVER_GPU_INFO_CMD
    ]


# ------------------------------------------------------------------
# the command
# ------------------------------------------------------------------


def test_probe_without_the_image_label_keeps_the_image_out_of_the_host_command():
    cmd = prerun_host_probe_command(
        docker_image=_IMAGE, image_label=None, miner_hotkey=_HOTKEY, with_power=True
    )
    assert "t LABEL " not in cmd
    assert _IMAGE not in cmd
    out = _stdout().replace("LABEL\t1\nLABEL_RC\t0\n", "")
    assert "LABEL" not in out
    assert parse_prerun_host_probe(out, with_power=True, with_label=False).image_label_value is None
    # a probe that expects the label still refuses an output without it
    with pytest.raises(PrerunHostProbeParseError):
        parse_prerun_host_probe(out, with_power=True)


def test_shared_device_nodes_command_whole_host_only_is_the_tail_of_the_whole_host_command():
    partial = shared_device_nodes_command(is_whole_host_rental=False)
    whole = shared_device_nodes_command(is_whole_host_rental=True)
    tail = shared_device_nodes_command(is_whole_host_rental=True, whole_host_only=True)
    assert "/dev/infiniband" not in partial and "nvidia-caps" not in partial
    assert "/dev/infiniband" in whole and "find /dev/nvidia-caps-imex-channels" in whole
    assert "nvswitch" not in partial and "/dev/nvidia-nvlink" not in partial
    assert "/dev/nvidia-nvswitchctl" in tail and "/dev/nvidia-nvlink" in tail
    assert "$rdma_globs; do" in tail
    assert "find /dev/nvidia-caps-imex-channels" in tail
    assert "/dev/nvidiactl" not in tail


# ------------------------------------------------------------------
# the parser
# ------------------------------------------------------------------


def test_parser_device_node_sections_ignore_the_exit_status_like_the_per_command_path():
    # `for p in …; do [ -e "$p" ] && …; done` exits 1 when the last node is absent; the live path
    # never read that status, so an exit 1 with nodes listed is still a listing (and an empty one
    # is "no nodes", not a failure)
    stdout = (
        _stdout()
        .replace("GPUDEV_RC\t0", "GPUDEV_RC\t2")
        .replace("SHARED_RC\t0", "SHARED_RC\t1")
        .replace("SHAREDW_RC\t0", "SHAREDW_RC\t1")
    )
    probe = parse_prerun_host_probe(stdout, with_power=True)
    assert probe.gpu_device_nodes == ("/dev/nvidia0", "/dev/nvidia1")
    assert probe.shared_nodes_for(is_whole_host_rental=True) == (
        "/dev/nvidiactl",
        "/dev/nvidia-uvm",
        "/dev/infiniband/uverbs0",
        "/dev/nvidia-caps-imex-channels/channel0",
    )


# ------------------------------------------------------------------
# the command and the parser together (sh -c, docker stub)
# ------------------------------------------------------------------


_DOCKER_STUB = """#!/bin/sh
case "$1 $2" in
  "ps -a")
    if [ "$3" = "-q" ]; then printf 'c1\\nc2\\n'; else printf 'pod_a\\nfiller_b\\nother\\n'; fi ;;
  "volume ls") printf 'volume_a vloopback:latest\\nvolume_b local\\n' ;;
  "inspect --format") printf 'volume_a\\n\\nvolume_a\\n' ;;
  "image inspect") printf '%s\\n' "$LABEL_VALUE" ;;
  "ps --format") printf 'health_check_1\\n' ;;
  *) echo "unexpected: $*" >&2; exit 9 ;;
esac
"""


_NVIDIA_SMI_STUB = (
    "#!/bin/sh\nexit 1\n"  # a host without a working driver: the section fails, never lists
)


def _run_probe_in_sh(tmp_path, *, label_value: str = "1", with_power: bool = True) -> str:
    stub = tmp_path / "docker"
    stub.write_text(_DOCKER_STUB)
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    # PATH starts with tmp_path, so this stub shadows a real nvidia-smi on a GPU test host
    smi = tmp_path / "nvidia-smi"
    smi.write_text(_NVIDIA_SMI_STUB)
    smi.chmod(smi.stat().st_mode | stat.S_IXUSR)
    cmd = prerun_host_probe_command(
        docker_image=_IMAGE,
        image_label=_ENCRYPTED_VOLUME_IMAGE_LABEL,
        miner_hotkey=_HOTKEY,
        with_power=with_power
    )
    cmd = cmd.replace("/usr/bin/docker", str(stub))
    env = {**os.environ, "LABEL_VALUE": label_value, "PATH": f"{tmp_path}:/usr/bin:/bin"}
    return subprocess.run(
        ["sh", "-c", cmd], capture_output=True, text=True, env=env, check=False
    ).stdout


def test_probe_through_sh_multiline_label_cannot_forge_another_section(tmp_path):
    # every line of a command's output gets that command's tag — an image label cannot inject a PS line
    probe = parse_prerun_host_probe(
        _run_probe_in_sh(tmp_path, label_value="1\nPS\tpod_evil"), with_power=True
    )
    assert probe.container_names == ("pod_a", "filler_b", "other")
    assert probe.image_label_value == "1\nPS\tpod_evil"
    assert probe.image_label_value != "1"


# ------------------------------------------------------------------
# probe_prerun_host is never fatal
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_slow_host_listing_is_ended_on_the_host_and_the_probe_falls_back(svc_fixture):
    """1-2 Dec 2026 node 66a1903d: the probe ran unbounded on the host, a slow listing kept sshd's only session
    after the channel close, and the create failed at prerun_host_probe ("channel close not confirmed")."""
    opened: list[str] = []

    async def create_process(command, *args, **kwargs):
        opened.append(command)
        # what the host answers once `timeout` ends the slow listing: exit 124, the sections read so far
        ended = Mock(exit_status=124, stdout="PS\tpod-a\n", stderr="")
        return Mock(wait=AsyncMock(return_value=ended), wait_closed=AsyncMock(), close=Mock())

    probe = await svc_fixture.probe_prerun_host(
        Mock(create_process=create_process),
        docker_image="img:1",
        with_power=True,
        miner_hotkey="hk",
        log_extra={},
        with_label=False,
    )

    assert probe is None
    timeout_s = ds_module._PRERUN_HOST_PROBE_TIMEOUT_SECONDS
    assert opened == [
        ds_module._host_bounded_command(
            prerun_host_probe_command(docker_image="img:1", image_label=None, with_power=True, miner_hotkey="hk"),
            timeout_s,
        )
    ]


# ------------------------------------------------------------------
# consumers: same result, no listing command
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gpu_config_with_probe_matches_live_partial_rental():
    proc = "GPU-1, 0\nGPU-2, 1\n"
    live = _ssh(_ssh_result(stdout=proc), _ssh_result(), _ssh_result(stdout="/dev/nvidiactl\n/dev/nvidia-uvm\n"))
    from_live = await build_gpu_docker_config_for_executor(live, ["GPU-2"])
    probe = _probe(
        gpu_minor_map_stdout=proc,
        shared_nodes=("/dev/nvidiactl", "/dev/nvidia-uvm"),
        shared_nodes_whole_host_only=("/dev/infiniband/uverbs0", "/dev/nvidia-caps-imex-channels/channel0"),
    )
    probed = _ssh(_ssh_result())
    from_probe = await build_gpu_docker_config_for_executor(probed, ["GPU-2"], host_probe=probe)
    assert from_probe == from_live
    assert [d.path_on_host for d in from_probe.device_mounts] == [
        "/dev/lium-gpu/GPU-2",
        "/dev/nvidiactl",
        "/dev/nvidia-uvm",
    ]
    assert len(_cmds(live)) == 3 and _cmds(probed) == [LINK_GPUS_CMD]


@pytest.mark.asyncio
async def test_gpu_config_with_probe_whole_host_gets_the_whole_host_nodes():
    probe = _probe(
        gpu_minor_map_stdout="GPU-1, 0\nGPU-2, 1\n",
        gpu_device_nodes=("/dev/nvidia0", "/dev/nvidia1"),
        shared_nodes=("/dev/nvidiactl",),
        shared_nodes_whole_host_only=("/dev/infiniband/uverbs0", "/dev/nvidia-caps-imex-channels/channel0"),
    )
    ssh = _ssh()
    by_uuid = await build_gpu_docker_config_for_executor(ssh, ["GPU-1", "GPU-2"], host_probe=probe)
    whole_node = await build_gpu_docker_config_for_executor(ssh, None, host_probe=probe)
    expected = [
        "/dev/nvidia0",
        "/dev/nvidia1",
        "/dev/nvidiactl",
        "/dev/infiniband/uverbs0",
        "/dev/nvidia-caps-imex-channels/channel0",
    ]
    assert [d.path_on_host for d in by_uuid.device_mounts] == expected
    assert [d.path_on_host for d in whole_node.device_mounts] == expected
    default_job = await build_gpu_docker_config_for_executor(ssh, None, host_probe=probe, rdma=False)
    assert [d.path_on_host for d in default_job.device_mounts] == [n for n in expected if "infiniband" not in n]
    assert _cmds(ssh) == []


@pytest.mark.asyncio
async def test_gpu_config_with_probe_missing_uuid_still_consults_xml_live():
    probe = _probe(gpu_minor_map_stdout="GPU-1, 0\n", shared_nodes=("/dev/nvidiactl",))
    ssh = _ssh(_ssh_result(exit_status=1, stderr="no nvidia-smi"))
    # the kernel map lacks GPU-9 → nvidia-smi XML is asked live → fails → fail closed
    with pytest.raises(MissingRentedGpuError):
        await build_gpu_docker_config_for_executor(ssh, ["GPU-9"], host_probe=probe)
    assert _cmds(ssh) == ["nvidia-smi -q -x"]


@pytest.mark.asyncio
async def test_gpu_config_failed_proc_section_queries_live():
    probe = _probe(gpu_minor_map_stdout=None, shared_nodes=("/dev/nvidiactl",))
    ssh = _ssh(_ssh_result(stdout="GPU-1, 0\n"))
    config = await build_gpu_docker_config_for_executor(ssh, ["GPU-1"], host_probe=probe)
    assert _cmds(ssh) == [HOST_PROC_GPU_INFO_CMD]
    assert [d.path_on_host for d in config.device_mounts] == ["/dev/nvidia0", "/dev/nvidiactl"]


# ------------------------------------------------------------------
# create_container wiring
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_create_container_without_an_encrypted_volume_probes_without_the_label(svc_fixture, monkeypatch):
    svc = svc_fixture
    _wire(svc, monkeypatch, _deploy_ssh_client(), probe_result=_probe())
    result = await _run_create_container(svc, _deploy_payload())
    assert type(result).__name__ == "ContainerCreated", getattr(result, "msg", "")
    svc.probe_prerun_host.assert_awaited_once()
    assert svc.probe_prerun_host.await_args.kwargs["with_label"] is False
    svc._image_has_encrypted_volume_label.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", [WorkloadKind.CUSTOMER_RENTAL, WorkloadKind.FILLER])
async def test_create_container_asks_for_rdma_devices_for_a_rental_only(svc_fixture, monkeypatch, kind):
    from services import docker_service as ds

    _wire(svc_fixture, monkeypatch, _deploy_ssh_client(), probe_result=_probe())
    await _run_create_container(svc_fixture, _deploy_payload(workload_kind=kind))
    assert ds.build_gpu_docker_config_for_executor.await_args.kwargs["rdma"] is (kind == WorkloadKind.CUSTOMER_RENTAL)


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


def _probe_kwarg(mock) -> object:
    return mock.await_args.kwargs.get("host_probe")


@pytest.mark.asyncio
async def test_create_container_probes_once_and_hands_it_to_every_consumer(
    svc_fixture, monkeypatch
):
    svc = svc_fixture
    ssh_client = _deploy_ssh_client()
    probe = _probe(port_check_container_names=("health_check_1",))
    _wire(svc, monkeypatch, ssh_client, probe_result=probe)
    payload = _deploy_payload(enable_volume_encryption=True, is_sysbox=True)
    result = await _run_create_container(svc, payload)
    assert type(result).__name__ == "ContainerCreated", getattr(result, "msg", "")
    svc.probe_prerun_host.assert_awaited_once()
    assert svc.probe_prerun_host.await_args.kwargs["docker_image"] == payload.docker_image
    assert svc.probe_prerun_host.await_args.kwargs["with_power"] is True
    assert svc.probe_prerun_host.await_args.kwargs["with_label"] is True
    for m in (
        svc.clean_existing_containers,
        svc.clean_stale_vloopback_volumes,
        svc.sweep_stale_cache_volumes,
        svc.select_affordable_cache_volumes,
        svc.reclaim_dphn_cache_for_rental,
        svc._image_has_encrypted_volume_label,
    ):
        assert _probe_kwarg(m) is probe, m
    from services import docker_service as ds

    assert _probe_kwarg(ds.build_gpu_docker_config_for_executor) is probe
    assert _probe_kwarg(ds.restore_tracked_gpu_power_limits) is probe
    # the restore beside the volume step: a closed session can still count when the next one opens, and the create's
    # own command needs its two as well (OpenSSH's default MaxSessions is 10)
    beside_the_volume_step = ds.restore_tracked_gpu_power_limits.await_args_list[0].kwargs["concurrency"]
    assert 2 * (beside_the_volume_step + 1) <= 10
    port_check = svc.wait_for_port_check_containers.await_args.kwargs
    assert port_check["probed_container_names"] is probe.port_check_container_names
    # the last-resort raise runs minutes after the probe and never takes it
    assert "host_probe" not in ds.raise_low_power_limits_to_default.await_args.kwargs


@pytest.mark.asyncio
async def test_a_filler_cap_after_the_early_gpu_power_restore_is_restored_before_docker_run(svc_fixture, monkeypatch):
    svc = svc_fixture
    _wire(svc, monkeypatch, _deploy_ssh_client(), probe_result=_probe())
    events: list[str] = []
    early_restore_done = asyncio.Event()

    async def restore(*_args, **_kwargs) -> int:
        events.append("restore")
        early_restore_done.set()
        return 0

    async def volume_create_while_a_filler_caps(*_args, **_kwargs) -> None:
        await asyncio.wait_for(early_restore_done.wait(), 1)
        events.append("filler cap")

    monkeypatch.setattr("services.docker_service.restore_tracked_gpu_power_limits", AsyncMock(side_effect=restore))
    monkeypatch.setattr(svc, "create_local_volume", AsyncMock(side_effect=volume_create_while_a_filler_caps))
    svc._run_rental_docker_create_with_port_retry.side_effect = lambda *_a, **_k: events.append("docker run")

    result = await _run_create_container(svc, _deploy_payload())

    assert type(result).__name__ == "ContainerCreated", getattr(result, "msg", "")
    assert events == ["restore", "filler cap", "restore", "docker run"]


@pytest.mark.asyncio
async def test_a_power_limit_lowered_without_a_record_after_the_early_raise_is_raised_before_docker_run(
    svc_fixture, monkeypatch
):
    svc = svc_fixture
    _wire(svc, monkeypatch, _deploy_ssh_client(), probe_result=_probe())
    events: list[str] = []
    early_raise_done = asyncio.Event()

    async def live_raise(*_args, **_kwargs) -> int:
        events.append("live raise")
        early_raise_done.set()
        return 0

    async def volume_create_while_the_host_lowers_a_limit(*_args, **_kwargs) -> None:
        await asyncio.wait_for(early_raise_done.wait(), 1)
        events.append("limit lowered, no record")

    monkeypatch.setattr("services.docker_service.raise_low_power_limits_to_default", AsyncMock(side_effect=live_raise))
    monkeypatch.setattr(svc, "create_local_volume", AsyncMock(side_effect=volume_create_while_the_host_lowers_a_limit))
    svc._run_rental_docker_create_with_port_retry.side_effect = lambda *_a, **_k: events.append("docker run")

    result = await _run_create_container(svc, _deploy_payload())

    assert type(result).__name__ == "ContainerCreated", getattr(result, "msg", "")
    assert events == ["live raise", "limit lowered, no record", "live raise", "docker run"]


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


def _relisting_commands(ssh_client) -> list[str]:
    return [
        cmd
        for cmd in _cmds(ssh_client)
        if cmd.startswith("/usr/bin/docker volume ls")  # the flatten wait holds one too, to find Docker's disk
        or cmd == DOCKER_MOUNTED_VOLUME_NAMES_CMD
        or cmd == port_check_containers_command("miner")
    ]


def _fresh_sizing_payload(**over):
    # the DAH-2183 contract: the volume is sized on the host's free disk; the backend orders what the listing gave
    return _deploy_payload(disk_share=0.5, volume_limit_gb=40, min_volume_gb=2, **over)


@pytest.mark.asyncio
# the last row: the removal at SSH connect ran its rm, then a MaxSessions=1 sshd busy with the probes refused it a channel
@pytest.mark.parametrize(("probe_saw_the_filler", "removal_lost_its_channel"), [(True, False), (False, False), (False, True)],
                         ids=["probe_listed_the_filler", "probe_listed_after_the_removal", "removal_lost_its_channel_after_its_rm"])
async def test_customer_create_keeps_the_listings_but_not_the_volume_facts_after_removing_only_a_filler(
    svc_fixture, monkeypatch, probe_saw_the_filler, removal_lost_its_channel
):
    """Only the containers are listed again, after a removal at SSH connect (DAH-4459); whether the probe listed the host
    before or after that removal, it hands on a listing without the filler. The rm freed disk, so the volume is sized on a live probe, never the early one."""
    svc = svc_fixture
    gb = ds_module._FRESH_SIZING_GB_BYTES
    probe = _probe_with_containers(*(["filler_x"] if probe_saw_the_filler else []), "pod_keep")
    ssh_client = _wire_customer_create_over_the_host(
        svc, monkeypatch, probe=probe, containers_on_host=("filler_x", "pod_keep")
    )
    svc.probe_volume_host = AsyncMock(
        side_effect=[VolumeHostProbe("/var/lib/docker", size * gb, [], True) for size in (100, 140)]
    )
    monkeypatch.delattr(svc, "resolve_volume_sizing")
    if removal_lost_its_channel:
        svc.remove_fillers_at_ssh_connect = AsyncMock(side_effect=asyncssh.ChannelOpenError(1, "open failed"))
    # the backend protects a preempted filler's volume until its own filler delete
    payload = _fresh_sizing_payload(
        active_container_names=["pod_keep"], active_volume_names=["volume_keep", "volume_x"]
    )

    result = await _run_create_container(svc, payload)

    assert type(result).__name__ == "ContainerCreated", getattr(result, "msg", "")
    # the fail-closed pid_max read every rental makes first and the host RAM read that clamps its memory limit,
    # the host memory guard, then the listing that finds the filler and the rm with its confirming listing in one
    # command — the removal starts only once the host reads succeed
    assert "pod_ssh_host_key" in _cmds(ssh_client)[-1]
    assert _cmds(ssh_client)[:-1] == [
        "cat /proc/sys/kernel/pid_max",
        "cat /proc/meminfo",
        host_memory_guard_script(),
        *([] if removal_lost_its_channel else [DOCKER_PS_ALL_NAMES_IDS_CMD, _FILLER_X_REMOVAL, DOCKER_PS_ALL_NAMES_IDS_CMD, _VOLUME_X_REMOVAL]),
        # the sizing measures the disk under the node flatten lock
        next((c for c in _cmds(ssh_client) if c.startswith(flatten_wait_command()[:40])), "no flatten wait"),
    ]
    assert _relisting_commands(ssh_client) == []
    handed_on = _probe_kwarg(svc.select_affordable_cache_volumes)
    assert (handed_on.container_names, handed_on.mounted_volume_names) == (("pod_keep",), ("volume_keep",))
    svc.probe_prerun_host.assert_awaited_once()
    # 0.5 x (free - 20 GB overhead), two thirds of it the volume: the early 100 GB -> 26, the live 140 GB -> 40
    assert svc.create_local_volume.await_args.kwargs["limit"] == 40


_FILLER_X_REMOVAL = _remove_and_list_containers_command(["filler_x"], [])
_VOLUME_X_REMOVAL = "timeout -k 2 10 /usr/bin/docker volume rm volume_x"
_POD_OLD_REMOVAL = _remove_and_list_containers_command(["pod_old"], ["volume_old"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("containers", "active_volume_names", "docker_rm_exit", "ps_after_rm", "listing_after_rm_exit", "removals"),
    [
        (("filler_x", "pod_old"), ["volume_x"], 0, "pod_old", 0, [_FILLER_X_REMOVAL, _POD_OLD_REMOVAL]),  # a pod beside the filler
        (("filler_x",), [], 0, "", 0, [_remove_and_list_containers_command(["filler_x"], ["volume_x"])]),  # the filler's volume
        (("filler_x",), ["volume_x"], 0, "filler_x\n", 0, [_FILLER_X_REMOVAL]),  # the filler survived the rm
        (("filler_x",), ["volume_x"], 1, "", 0, [_FILLER_X_REMOVAL]),  # the rm failed although the filler is gone
        (("filler_x",), ["volume_x"], 0, "", 1, [_FILLER_X_REMOVAL]),  # the confirming listing failed
    ],
)
async def test_customer_create_relists_after_any_other_removal(
    svc_fixture, monkeypatch, containers, active_volume_names, docker_rm_exit, ps_after_rm, listing_after_rm_exit, removals
):
    """Every removal but a clean filler-only one lists the host again; nothing is removed twice."""
    svc = svc_fixture
    ssh_client = _wire_customer_create_over_the_host(
        svc,
        monkeypatch,
        probe=_probe_with_containers(*containers),
        docker_rm_exit=docker_rm_exit,
        ps_after_rm=ps_after_rm,
        listing_after_rm_exit=listing_after_rm_exit,
    )

    result = await _run_create_container(
        svc, _deploy_payload(active_volume_names=active_volume_names)
    )

    assert type(result).__name__ == "ContainerCreated", getattr(result, "msg", "")
    assert _removal_commands(ssh_client) == removals
    # the stub host lists no volume, so the vloopback sweep stops before its mounted-volume listing
    assert _relisting_commands(ssh_client) == [
        DOCKER_VOLUME_LS_NAME_DRIVER_CMD,
        '/usr/bin/docker volume ls --format "{{.Name}}"',
        port_check_containers_command("miner"),
    ]
    assert svc.probe_volume_host.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("pod_limit, created", [(5, True), (0.1, False)])
async def test_an_ended_pod_gets_its_own_longer_removal_limit(svc_fixture, monkeypatch, pod_limit, created):
    """DAH-9183: a Spot pod's processes can take over a minute to exit after a Secure renter took the node."""
    monkeypatch.setattr(ds_module, "_CUSTOMER_CONTAINER_REMOVAL_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr(ds_module, "_ENDED_POD_REMOVAL_TIMEOUT_SECONDS", pod_limit)
    svc = svc_fixture
    ssh_client = _wire_customer_create_over_the_host(
        svc, monkeypatch, probe=_probe_with_containers("pod_x"), docker_rm_seconds=0.4
    )

    result = await _run_create_container(svc, _deploy_payload())

    assert [cmd for cmd in _cmds(ssh_client) if "/usr/bin/docker rm -fv" in cmd]
    assert (type(result).__name__ == "ContainerCreated") is created, getattr(result, "msg", "")
    if not created:
        assert result.failure_step == "container_cleanup"


@pytest.mark.asyncio
async def test_customer_create_whose_filler_removal_times_out_fails_at_its_own_step(
    svc_fixture, monkeypatch
):
    """A filler rm that times out, its processes not shown exiting, fails the create, never hangs it; at
    filler_removal_stuck (DAH-5012), not container_cleanup, which the backend counts against the node."""
    # the filler stays listed, so the create re-sends its rm until this deadline before failing
    monkeypatch.setattr(ds_module, "_CUSTOMER_CONTAINER_REMOVAL_TIMEOUT_SECONDS", 1)
    svc = svc_fixture
    ssh_client = _wire_customer_create_over_the_host(
        svc,
        monkeypatch,
        probe=_probe_with_containers("filler_x"),
        docker_rm_raises=asyncssh.TimeoutError(None, None, None, None, None, None, "", ""),
    )

    result = await _run_create_container(svc, _deploy_payload(active_volume_names=["volume_x"]))

    assert type(result).__name__ == "FailedContainerRequest"
    assert result.failure_step == "filler_removal_stuck"
    removal, *resent = [call for call in ssh_client.run.await_args_list if call.args[0].startswith("/usr/bin/docker rm -fv")]
    assert removal.kwargs["timeout"] == ds_module._FILLER_ONLY_RM_TIMEOUT_SECONDS
    assert resent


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


def _removal_commands(ssh_client) -> list[str]:
    return [cmd for cmd in _cmds(ssh_client) if cmd.startswith("/usr/bin/docker rm -fv")]


_REMOVED_AT_SSH_CONNECT_ID = "a" * 64
_RECREATED_ID = "b" * 64


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("id_in_cleanup_listing", "removed_ids", "docker_rm_seconds", "probes_seconds", "after_the_first_removal"),
    [
        # the instance removed at SSH connect, in a listing read before that removal: not removed twice
        (_REMOVED_AT_SSH_CONNECT_ID, [_REMOVED_AT_SSH_CONNECT_ID], 0, 0, []),
        # a listing without IDs: the removal at SSH connect still targets the ID it listed, not the name
        (None, [_REMOVED_AT_SSH_CONNECT_ID], 0, 0, []),
        # the kill is issued only after the image inspect shows the early host probe is the one the create keeps
        # (review on lium-io#2364: no probe that can still fail the create comes after the rm)
        (None, [_REMOVED_AT_SSH_CONNECT_ID], 0, 0.05, ["docker run"]),
        # safety order: a PEARL filler is gone before its cap is lifted (beside the volume create, and again
        # right before docker run), and the Dolphin cache is reclaimed only once the filler that mounts it is gone
        (None, [_REMOVED_AT_SSH_CONNECT_ID], 0.05, 0, ["cache reclaim", "docker run", "power restore", "power restore"]),
    ],
    ids=["same_instance", "cleanup_listing_without_ids", "after_the_image_inspect",
         "before_power_restore_cache_reclaim_and_docker_run"],
)
async def test_the_filler_removed_at_ssh_connect_goes_first_and_only_once(
    svc_fixture, monkeypatch, id_in_cleanup_listing, removed_ids, docker_rm_seconds, probes_seconds, after_the_first_removal
):
    svc = svc_fixture
    probe = _probe_with_containers("filler_x")
    if id_in_cleanup_listing:
        probe.container_ids["filler_x"] = id_in_cleanup_listing
    ssh_client = _wire_customer_create_over_the_host(
        svc,
        monkeypatch,
        probe=probe,
        container_ids={"filler_x": _REMOVED_AT_SSH_CONNECT_ID},
        docker_rm_seconds=docker_rm_seconds,
    )
    events: list[str] = []  # each removal command and step, once it answered
    host = ssh_client.run.side_effect

    async def run(cmd, *args, **kwargs):
        answer = await host(cmd, *args, **kwargs)
        events.extend([cmd] if cmd.startswith("/usr/bin/docker rm -fv") else [])
        return answer

    def recorded(event: str, call, seconds: float = 0):
        async def record(*args, **kwargs):
            await asyncio.sleep(seconds)
            answer = await call(*args, **kwargs)
            events.append(event)
            return answer

        return record

    ssh_client.run.side_effect = run
    docker_client = _docker_client(svc)
    docker_client.local_image_repo_digests = recorded(
        "image inspected", docker_client.local_image_repo_digests, probes_seconds
    )
    svc.probe_prerun_host = AsyncMock(side_effect=recorded("host probed", svc.probe_prerun_host, probes_seconds))
    svc._restore_gpu_power_for_uncapped_pod = recorded("power restore", AsyncMock())
    svc.reclaim_dphn_cache_for_rental = recorded("cache reclaim", AsyncMock(return_value=False))
    svc._run_rental_docker_create_with_port_retry = recorded("docker run", AsyncMock(return_value="cid"))

    result = await _run_create_container(svc, _deploy_payload(active_volume_names=["volume_x"]))

    assert type(result).__name__ == "ContainerCreated", getattr(result, "msg", "")
    removals = [_remove_and_list_containers_command([removed_id], []) for removed_id in removed_ids]
    assert [event for event in events if event.startswith("/usr/bin/docker rm -fv")] == removals
    assert events.index("docker run") > events.index(removals[-1])
    after = events[events.index(removals[0]) + 1 :]
    assert sorted(event for event in after if event in after_the_first_removal) == after_the_first_removal


@pytest.mark.asyncio
async def test_cleanup_lists_the_host_again_after_a_removal_at_ssh_connect(docker_service, monkeypatch):
    """DAH-4459: a filler created again under a name removed at SSH connect, after the probe listed the removed
    instance, is seen in a fresh listing with its own ID and removed by it, not kept on the probe's stale ID."""
    ran: list[str] = []

    async def _retry(ssh, command, _tag, **_kwargs):
        ran.append(command)

    monkeypatch.setattr("services.docker_service.retry_ssh_command", _retry)
    probe = _probe(container_names=("filler_x",), container_ids={"filler_x": _REMOVED_AT_SSH_CONNECT_ID})
    ssh = _ssh(_ssh_result(stdout=f"filler_x {_RECREATED_ID}\n"))

    removed = await docker_service.clean_existing_containers(
        ssh_client=ssh,
        default_extra={},
        pod_name="pod_new",
        clear_volume=False,
        host_probe=probe,
        removed_at_ssh_connect={"filler_x": _REMOVED_AT_SSH_CONNECT_ID},
    )

    assert removed == ["filler_x"]
    assert _cmds(ssh) == [DOCKER_PS_ALL_NAMES_IDS_CMD]
    assert ran == [f"/usr/bin/docker rm -fv {_RECREATED_ID}"]


@pytest.mark.asyncio
async def test_a_create_cancelled_at_ssh_connect_never_starts_the_filler_removal(svc_fixture, monkeypatch, caplog):
    """The removal is irreversible, so it starts only after the fail-closed host reads. A create cancelled
    at SSH connect (before those reads) must never have removed the filler, or a cancel would strand the
    host with neither workload — the ordering the review required at 65b84b3."""
    svc = svc_fixture
    ssh_client = _wire_customer_create_over_the_host(svc, monkeypatch, probe=_probe_with_containers("filler_x"))

    async def deleted(*args, **kwargs):
        raise RuntimeError("deleted")

    monkeypatch.setattr(svc, "_abort_if_cancelled_by_delete", AsyncMock(side_effect=deleted))

    result = await asyncio.wait_for(
        _run_create_container(svc, _deploy_payload(active_volume_names=["volume_x"])), timeout=2
    )

    assert type(result).__name__ == "FailedContainerRequest"
    assert result.failure_step == "ssh_connect"
    # the filler's docker rm never ran, no removal task lingers, and nothing is logged about a removal
    assert not [cmd for cmd in _cmds(ssh_client) if "/usr/bin/docker rm -fv" in cmd]
    assert not [
        task for task in asyncio.all_tasks() if "remove_fillers_at_ssh_connect" in repr(task.get_coro()) and not task.done()
    ]
    assert not [
        record for record in caplog.records
        if getattr(record.msg, "message", None) == "Filler removal at SSH connect failed before the cleanup step"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("container", "payload_fields", "bootstrap_restore", "commands"),
    [
        # nothing to remove: the commands of before, plus the removal's one read-only listing beside the probes
        ("pod_keep", {"active_container_names": ["pod_keep"], "active_volume_names": ["volume_keep"]}, False, [DOCKER_PS_ALL_NAMES_IDS_CMD]),
        # a filler create keeps protecting its sibling bundle (DAH-2465) and lists nothing at SSH connect; its
        # volume sweep lists the filler-labelled volumes, which the probe's listing cannot tell apart
        ("filler_sibling", {"workload_kind": WorkloadKind.FILLER, "active_container_names": ["filler_sibling"], "active_volume_names": ["volume_sibling"]}, False, [DOCKER_FILLER_VOLUME_LS_NAME_DRIVER_CMD]),
        # a bootstrap restore removes the filler at the cleanup step
        ("filler_x", {"active_volume_names": ["volume_x"]}, True, [_FILLER_X_REMOVAL, _VOLUME_X_REMOVAL]),
    ],
    ids=["customer_without_a_filler", "filler_create", "bootstrap_restore"],
)
async def test_only_a_customer_create_removes_fillers_at_ssh_connect(
    svc_fixture, monkeypatch, container, payload_fields, bootstrap_restore, commands
):
    svc = svc_fixture
    ssh_client = _wire_customer_create_over_the_host(svc, monkeypatch, probe=_probe_with_containers(container))
    monkeypatch.setattr(svc, "_run_bootstrap_restore", AsyncMock(side_effect=lambda **kwargs: kwargs["ssh_client"]))
    payload = _deploy_payload(**payload_fields)
    payload.bootstrap_restore = Mock(restore_log_id="restore-log") if bootstrap_restore else None

    result = await _run_create_container(svc, payload)

    assert type(result).__name__ == "ContainerCreated", getattr(result, "msg", "")
    # the fail-closed pid_max read every rental makes, the host RAM read and the host memory guard come first; only
    # then does the removal run (at SSH connect for a customer create, at the cleanup step for a bootstrap restore)
    assert "pod_ssh_host_key" in _cmds(ssh_client)[-1]
    model_cache_markers = ("Config.User", 'printf "%s\\n" "${HOME-}"', "_plain=")
    assert [
        cmd
        for cmd in _cmds(ssh_client)[:-1]
        if not any(marker in cmd for marker in model_cache_markers)
    ] == [
        "cat /proc/sys/kernel/pid_max",
        "cat /proc/meminfo",
        host_memory_guard_script(),
        *commands,
    ]
    svc.probe_prerun_host.assert_awaited_once()
    # the restore's removal at the cleanup step changed the host: its volume facts are probed again
    assert svc.probe_volume_host.await_count == (2 if bootstrap_restore else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bootstrap_restore", "raised_during_volume_creation", "live_raises"), [(False, 1, 2), (True, 0, 1)]
)
async def test_uncapped_pod_gets_gpu_power_back_while_its_volume_is_created(
    svc_fixture, monkeypatch, bootstrap_restore, raised_during_volume_creation, live_raises
):
    """DAH-3980: the live power query overlaps the volume create, unless a restore runs first."""
    svc = svc_fixture
    _wire_early_probes(svc, monkeypatch, image_present=True)
    monkeypatch.setattr(svc, "_run_bootstrap_restore", AsyncMock(side_effect=lambda **kwargs: kwargs["ssh_client"]))
    raise_low = AsyncMock(return_value=0)
    monkeypatch.setattr("services.docker_service.raise_low_power_limits_to_default", raise_low)
    raised_at_volume_creation: list[int] = []

    async def slow_create_local_volume(**kwargs):
        await asyncio.sleep(0.01)
        raised_at_volume_creation.append(raise_low.await_count)

    svc.create_local_volume = slow_create_local_volume
    payload = _deploy_payload()
    if bootstrap_restore:
        payload.bootstrap_restore = Mock(restore_log_id="restore-log")

    result = await _run_create_container(svc, payload)

    assert type(result).__name__ == "ContainerCreated", getattr(result, "msg", "")
    assert raised_at_volume_creation == [raised_during_volume_creation]
    assert raise_low.await_count == live_raises


def _slow_overlapped_operations(svc, monkeypatch) -> None:
    async def slow_probe(*args, **kwargs):
        await asyncio.sleep(0.03)
        return None

    async def slow_raise(*args, **kwargs):
        await asyncio.sleep(0.03)
        return 0

    svc.probe_prerun_host = AsyncMock(side_effect=slow_probe)
    svc.probe_volume_host = AsyncMock(side_effect=slow_probe)
    monkeypatch.setattr("services.docker_service.raise_low_power_limits_to_default", slow_raise)


@pytest.mark.asyncio
@pytest.mark.parametrize("probe_error", [None, SshSessionMayStillBeTakenError("channel open not answered")])
async def test_discarded_early_probe_ends_before_the_volume_probe_runs_again(svc_fixture, monkeypatch, probe_error):
    # one SSH session per host (MaxSessions=1): the second probe must not open a channel beside the first
    svc = svc_fixture
    _wire_early_probes(svc, monkeypatch, image_present=True)
    _slow_overlapped_operations(svc, monkeypatch)
    probes_running: list[int] = []

    async def probe_alone(*args, **kwargs):
        assert not probes_running, "a second volume probe started while the first still ran"
        probes_running.append(1)
        await asyncio.sleep(0.2)
        probes_running.pop()
        if probe_error:
            raise probe_error

    svc.probe_volume_host = AsyncMock(side_effect=probe_alone)
    svc.clean_stale_vloopback_volumes = AsyncMock(return_value=["volume_old"])

    result = await _run_create_container(svc, _deploy_payload())

    assert type(result).__name__ == ("FailedContainerRequest" if probe_error else "ContainerCreated"), getattr(result, "msg", "")
    assert svc.probe_volume_host.await_count == (1 if probe_error else 2)


@pytest.fixture
def svc_fixture():
    return DockerService(
        ssh_service=Mock(),
        redis_service=Mock(get_rented_machine=AsyncMock(return_value=None), rented_machines_synced=AsyncMock(return_value=True)),
        attestation_service=Mock(),
    )




@pytest.mark.asyncio
async def test_a_customer_create_waits_for_the_engy_cache_removal_before_it_sizes_and_runs_the_pod(
    svc_fixture, monkeypatch
):
    """DAH-5260: the scrape lists the 1561 GB kimi-k3 cache as free and the backend sizes the rental on it, so the
    pod fits only once the volume is gone. A slow `docker volume rm` must answer before the pod volume is sized and
    created and before `docker run`; a removal left running beside them would fail the create for want of disk."""
    svc = svc_fixture
    kimi = "engy_cache_hf_1561gb_kimi-k3-1a2b3c4d"
    ssh_client = _deploy_ssh_client()
    _wire(svc, monkeypatch, ssh_client, probe_result=_probe(volumes=(ProbedVolume(name=kimi, driver="local"),)))
    monkeypatch.delattr(svc, "reclaim_dphn_cache_for_rental")
    gb = 1024**3
    free = {"bytes": 2389 * gb}
    events: list[str] = []
    host = ssh_client.run.side_effect

    async def run(cmd, *args, **kwargs):
        if f"volume rm {kimi}" in cmd:
            await asyncio.sleep(0.2)  # the unlink of ~1.5 TB
            free["bytes"] += 1561 * gb
            events.append("cache volume removed")
        return host(cmd, *args, **kwargs)

    def recorded(event: str, answer: object = None):
        async def record(*_args, **_kwargs):
            events.append(event)
            return answer

        return record

    ssh_client.run.side_effect = run
    monkeypatch.setattr(svc, "get_docker_root_dir", AsyncMock(return_value="/var/lib/docker"))
    monkeypatch.setattr(svc, "_get_fs_available_bytes", AsyncMock(side_effect=lambda *_a: free["bytes"]))
    monkeypatch.setattr(
        svc, "resolve_volume_sizing", AsyncMock(side_effect=recorded("volume sized", ds_module.VolumeSizingResult(2620, 1310, "legacy"))),
    )
    monkeypatch.setattr(svc, "create_local_volume", AsyncMock(side_effect=recorded("volume created")))
    svc._run_rental_docker_create_with_port_retry.side_effect = recorded("docker run")

    result = await _run_create_container(svc, _deploy_payload(volume_limit_gb=2620, storage_limit_gb=1310))

    assert type(result).__name__ == "ContainerCreated", getattr(result, "msg", "")
    assert events == ["cache volume removed", "volume sized", "volume created", "docker run"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("clamped_gb", "created"), [(2500, True), (1059, False)])
async def test_a_rental_volume_clamped_far_below_the_order_fails_the_create(
    svc_fixture, monkeypatch, clamped_gb, created
):
    """DAH-5260: a removal that failed leaves less disk than the listing; the reclaim clamps the volume. Within 5% of the
    2620 GB order the pod is created; 1059 GB is a short-change, so the create fails and the backend's rent retry moves
    the pod to another node."""
    svc = svc_fixture
    _wire(svc, monkeypatch, _deploy_ssh_client(), probe_result=_probe())

    async def clamp(*, payload, **_kwargs):
        payload.volume_limit_gb = clamped_gb
        return True

    monkeypatch.setattr(svc, "reclaim_dphn_cache_for_rental", AsyncMock(side_effect=clamp))
    monkeypatch.setattr(
        svc, "resolve_volume_sizing", AsyncMock(return_value=ds_module.VolumeSizingResult(clamped_gb, 1310, "legacy"))
    )

    result = await _run_create_container(svc, _deploy_payload(volume_limit_gb=2620, storage_limit_gb=1310))

    if created:
        assert type(result).__name__ == "ContainerCreated", getattr(result, "msg", "")
    else:
        assert type(result).__name__ == "FailedContainerRequest"
        assert result.failure_step == ds_module.RENTAL_DISK_SHORT_STEP
        svc._run_rental_docker_create_with_port_retry.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("clamped_gb", "sized_gb", "created"), [(None, 106, True), (120, 120, True), (120, 106, False)]
)
async def test_the_ordered_share_is_checked_on_the_final_volume_size_only_after_a_clamp(
    svc_fixture, monkeypatch, clamped_gb, sized_gb, created
):
    """DAH-5260: the 95% check runs on the size the volume is created with, and only when a cache removal failed (the
    reclaim clamped the order). The fresh sizing alone often gives a rental under 95% with no cache on the
    node: those are created as before (Rustam, 3 Nov)."""
    svc = svc_fixture
    _wire(svc, monkeypatch, _deploy_ssh_client(), probe_result=_probe())

    async def reclaim(*, payload, **_kwargs):
        if clamped_gb is None:
            return False
        payload.volume_limit_gb = clamped_gb
        return True

    monkeypatch.setattr(svc, "reclaim_dphn_cache_for_rental", AsyncMock(side_effect=reclaim))
    monkeypatch.setattr(
        svc, "resolve_volume_sizing", AsyncMock(return_value=ds_module.VolumeSizingResult(sized_gb, 61, "fresh"))
    )

    result = await _run_create_container(svc, _deploy_payload(volume_limit_gb=123, storage_limit_gb=61))

    if created:
        assert type(result).__name__ == "ContainerCreated", getattr(result, "msg", "")
    else:
        assert type(result).__name__ == "FailedContainerRequest"
        assert result.failure_step == ds_module.RENTAL_DISK_SHORT_STEP
        assert "106 GB sized of 123 GB ordered" in result.detail
        svc._run_rental_docker_create_with_port_retry.assert_not_awaited()


@pytest.mark.parametrize(("switch_pci_addresses", "expected_nvswitch_nodes"), [([], []), (["0000:05:00.0"], ["/dev/nvidia-nvswitchctl"])])
def test_probe_whole_host_section_lists_nvswitch_nodes_only_with_a_switch(tmp_path, switch_pci_addresses, expected_nvswitch_nodes):
    # DAH-6184: the NVSwitch check must survive the shlex quoting `t SHARED '...'` wraps it in.
    (tmp_path / "dev").mkdir()
    for node in ("nvidiactl", "nvidia-nvswitchctl"):
        (tmp_path / "dev" / node).touch()
    switches = tmp_path / "proc" / "driver" / "nvidia-nvswitch" / "devices"
    switches.mkdir(parents=True)
    for pci_address in switch_pci_addresses:
        (switches / pci_address).mkdir()
    command = prerun_host_probe_command(docker_image="img:1", image_label=None, with_power=False, miner_hotkey="hk")
    command = command.replace("/dev/", f"{tmp_path}/dev/").replace("/proc/driver/", f"{tmp_path}/proc/driver/")

    stdout = subprocess.run(["sh", "-c", command], capture_output=True, text=True).stdout

    def section(tag):
        return [line.split("\t", 1)[1].removeprefix(str(tmp_path)) for line in stdout.splitlines() if line.startswith(f"{tag}\t")]

    assert section("SHARED") == ["/dev/nvidiactl"]  # a partial rental never gets the fabric's nodes
    assert section("SHAREDW") == expected_nvswitch_nodes


@pytest.mark.asyncio
@pytest.mark.parametrize("gpu_uuids", [None, ["GPU-1"]])
async def test_a_one_session_host_answers_the_host_reads_beside_the_early_probes(svc_fixture, monkeypatch, gpu_uuids):
    """Review on lium-platform#3256: on an sshd with MaxSessions=1 the early probe held the only session, the
    kernel.pid_max read was refused its channel, and the create failed at `host_pid_max` as the node's own miss."""
    svc = svc_fixture
    _wire_early_probes(svc, monkeypatch, image_present=True)
    sessions: list[str] = []

    def one_session(name: str):
        if sessions:
            raise asyncssh.ChannelOpenError(asyncssh.OPEN_ADMINISTRATIVELY_PROHIBITED, f"{name} beside {sessions[0]}")
        sessions.append(name)

    async def probe_holding_the_session(*args, **kwargs):
        one_session("probe")
        await asyncio.sleep(0.05)
        sessions.pop()
        return _probe()

    def reader(value: int):
        async def read(*args, **kwargs):
            try:
                one_session("read")
            except asyncssh.ChannelOpenError:
                return None  # what the real reader makes of a refused channel: a miss
            await asyncio.sleep(0.01)
            sessions.pop()
            return value

        return read

    svc.probe_prerun_host = AsyncMock(side_effect=probe_holding_the_session)
    svc.probe_volume_host = AsyncMock(return_value=None)
    monkeypatch.setattr(svc, "_read_host_pid_max", AsyncMock(side_effect=reader(4194304)))
    monkeypatch.setattr(svc, "_read_host_ram_kib", AsyncMock(side_effect=reader(64 * 1024 * 1024)))
    monkeypatch.setattr(svc, "_read_host_gpu_count", AsyncMock(side_effect=reader(8)))
    payload = _deploy_payload()
    payload.gpu_uuids = gpu_uuids

    result = await _run_create_container(svc, payload)

    assert type(result).__name__ == "ContainerCreated", getattr(result, "msg", "")
    assert svc._read_host_gpu_count.await_count == (1 if gpu_uuids else 0)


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


@pytest.mark.asyncio
async def test_a_host_read_miss_fails_at_its_own_step(svc_fixture, monkeypatch):
    """Review on lium-platform#3256: the backend counts a host read miss as the node's only under the step name this
    validator uses once the reads no longer share the session with the early probes."""
    svc = svc_fixture
    _wire_early_probes(svc, monkeypatch, image_present=True)
    monkeypatch.setattr(svc, "_read_host_pid_max", AsyncMock(return_value=None))

    result = await _run_create_container(svc, _deploy_payload())

    assert result.failure_step == ds_module.HOST_READ_PID_MAX_STEP == "host_read_pid_max"


@pytest.mark.asyncio
@pytest.mark.parametrize("pid_max", [None, 1000])
async def test_a_refused_pid_max_opens_no_further_host_read(svc_fixture, monkeypatch, pid_max):
    """Review on lium-io#2364: a host whose pid_max is unreadable or too low fails at the PID guard without the RAM read
    opening another channel, which a stalled host may never grant (asyncssh's timeout does not bound the open)."""
    svc = svc_fixture
    _wire_early_probes(svc, monkeypatch, image_present=True)
    monkeypatch.setattr(svc, "_read_host_pid_max", AsyncMock(return_value=pid_max))
    never_answers = asyncio.Event()
    monkeypatch.setattr(svc, "_read_host_ram_kib", AsyncMock(side_effect=lambda *a, **k: never_answers.wait()))

    result = await asyncio.wait_for(_run_create_container(svc, _deploy_payload()), 5)

    assert result.failure_step == ds_module.HOST_READ_PID_MAX_STEP
    svc._read_host_ram_kib.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_filler_create_cancelled_at_ssh_connect_cleans_up_only_after_the_host_reads(svc_fixture, monkeypatch):
    """Review on lium-io#2364: on an sshd with MaxSessions=1 a cancelled filler's cleanup that runs while the host
    reads still hold the session gets no channel, leaves the filler running and then lifts its power cap. The
    delete check, and so that cleanup, waits for the bounded reads to end."""
    svc = svc_fixture
    _wire_customer_create_over_the_host(svc, monkeypatch, probe=_probe_with_containers("filler_x"))
    reads_done = []

    async def slow_pid_max(_ssh):
        await asyncio.sleep(0.05)
        reads_done.append(True)
        return 4194304

    monkeypatch.setattr(svc, "_read_host_pid_max", slow_pid_max)
    seen_at_abort: list[bool] = []

    async def deleted(*args, **kwargs):
        seen_at_abort.append(bool(reads_done))
        raise RuntimeError("deleted")

    monkeypatch.setattr(svc, "_abort_if_cancelled_by_delete", AsyncMock(side_effect=deleted))

    await asyncio.wait_for(
        _run_create_container(svc, _deploy_payload(workload_kind=WorkloadKind.FILLER, active_volume_names=["volume_x"])),
        timeout=2,
    )

    assert seen_at_abort[:1] == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("read", "step"),
    [("_read_host_pid_max", "host_read_pid_max"), ("_read_host_ram_kib", "host_read_ram_kib")],
)
async def test_a_host_read_whose_channel_may_still_hold_the_session_stops_the_create_before_any_cleanup(
    svc_fixture, monkeypatch, read, step
):
    """Review on lium-io#2364: a timed-out read whose channel close is not confirmed may still hold a one-session
    sshd. The create stops at that read's step before the delete check, the filler cleanup or the power restore can
    put a command on the session."""
    svc = svc_fixture
    _wire_customer_create_over_the_host(svc, monkeypatch, probe=_probe_with_containers("filler_x"))
    monkeypatch.setattr(svc, "_read_host_pid_max", AsyncMock(return_value=4194304))
    monkeypatch.setattr(
        svc, read, AsyncMock(side_effect=ds_module.SshSessionMayStillBeTakenError("close not confirmed"))
    )
    monkeypatch.setattr(svc, "_abort_if_cancelled_by_delete", AsyncMock())

    result = await asyncio.wait_for(
        _run_create_container(svc, _deploy_payload(workload_kind=WorkloadKind.FILLER, active_volume_names=["volume_x"])),
        timeout=5,
    )

    assert result.failure_step == step
    svc._abort_if_cancelled_by_delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_timed_out_host_memory_guard_whose_channel_may_still_hold_the_session_stops_the_create(
    svc_fixture, monkeypatch
):
    """Review on lium-io#2405: the guard runs on the host reads' session. A guard that times out and whose channel close
    is not confirmed may still hold a one-session sshd, so the create stops at the guard's step before the delete
    check, the filler cleanup or the power restore can put a command on the session."""
    svc = svc_fixture
    ssh_client = _wire_customer_create_over_the_host(svc, monkeypatch, probe=_probe_with_containers("filler_x"))
    answer_through_run = ssh_client.create_process

    async def create_process(command, *args, **kwargs):
        if command != host_memory_guard_script():
            return await answer_through_run(command, *args, **kwargs)
        never = asyncio.Event()  # the guard neither ends nor confirms its channel closed
        return Mock(wait=AsyncMock(side_effect=never.wait), wait_closed=AsyncMock(side_effect=never.wait), close=Mock())

    ssh_client.create_process = create_process
    monkeypatch.setattr(ds_module, "HOST_MEMORY_GUARD_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(svc, "_abort_if_cancelled_by_delete", AsyncMock())

    result = await asyncio.wait_for(
        _run_create_container(svc, _deploy_payload(workload_kind=WorkloadKind.FILLER, active_volume_names=["volume_x"])),
        timeout=5,
    )

    assert result.failure_step == ds_module.HOST_MEMORY_GUARD_STEP == "host_memory_guard"
    svc._abort_if_cancelled_by_delete.assert_not_awaited()
    svc.probe_prerun_host.assert_not_awaited()


@pytest.mark.asyncio
async def test_early_probes_start_only_after_host_reads_succeed_while_docker_connects(
    svc_fixture, monkeypatch
):
    """Review on lium-io#2364: the early probes start only after the host reads succeeded, also when a read fails while
    the Docker connection is still opening."""
    svc = svc_fixture
    _wire_early_probes(svc, monkeypatch, image_present=True)
    monkeypatch.setattr(
        svc, "_read_host_pid_max", AsyncMock(side_effect=ds_module.SshSessionMayStillBeTakenError("close not confirmed"))
    )
    factory = svc.rental_docker_client_factory
    docker_ready = factory.__aenter__

    async def slow_docker_connect():
        await asyncio.sleep(0.05)  # the reads fail while Docker still connects
        return await docker_ready()

    # `async with` looks __aenter__ up on the type
    monkeypatch.setattr(type(factory), "__aenter__", lambda self: slow_docker_connect())

    result = await asyncio.wait_for(_run_create_container(svc, _deploy_payload(volume_limit_gb=10)), 5)

    assert result.failure_step == ds_module.HOST_READ_PID_MAX_STEP
    svc.probe_prerun_host.assert_not_awaited()
    svc.probe_volume_host.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_filler_cancelled_before_docker_connects_cleans_up_with_no_early_probe_on_the_one_session(
    svc_fixture, monkeypatch
):
    """Review on lium-io#2364: the host reads end while Docker still connects; a delete flagged before the first delete
    check makes that check clean up. On a one-session sshd no early probe may hold the session through that cleanup."""
    svc = svc_fixture
    _wire_early_probes(svc, monkeypatch, image_present=True)
    session_holders: list[str] = []

    async def probe_holding_the_session(*args, **kwargs):
        session_holders.append("probe")
        await asyncio.sleep(0.2)
        session_holders.remove("probe")
        return _probe()

    svc.probe_prerun_host = AsyncMock(side_effect=probe_holding_the_session)
    held_at_cleanup: list[list[str]] = []

    async def cleanup(*args, **kwargs):
        held_at_cleanup.append(list(session_holders))
        return False

    monkeypatch.setattr(svc, "cleanup_failed_container_creation", AsyncMock(side_effect=cleanup))
    monkeypatch.setattr(ds_module, "restore_filler_pod_gpu_power_limits", AsyncMock())
    monkeypatch.setattr(ds_module.inflight_creates, "is_cancelled", lambda pod_id: True)
    factory = svc.rental_docker_client_factory
    docker_ready = factory.__aenter__

    async def slow_docker_connect():
        await asyncio.sleep(0.05)  # the reads are done, Docker still connects
        return await docker_ready()

    monkeypatch.setattr(type(factory), "__aenter__", lambda self: slow_docker_connect())

    await asyncio.wait_for(
        _run_create_container(svc, _deploy_payload(workload_kind=WorkloadKind.FILLER, active_volume_names=["volume_x"])),
        timeout=5,
    )

    assert held_at_cleanup and held_at_cleanup[0] == []
    svc.probe_prerun_host.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_cancelled_filler_cleanup_waits_for_a_started_probe_and_stops_on_a_taken_session(svc_fixture, monkeypatch):
    """Review on lium-io#2364: a cancelled filler's cleanup runs only once a started early probe has ended; a probe
    whose channel may still hold the one session stops the cleanup and the power restore."""
    svc = svc_fixture
    payload = _deploy_payload(workload_kind=WorkloadKind.FILLER)
    monkeypatch.setattr(ds_module.inflight_creates, "is_cancelled", lambda pod_id: True)
    restore = AsyncMock()
    monkeypatch.setattr(ds_module, "restore_filler_pod_gpu_power_limits", restore)
    order: list[str] = []
    monkeypatch.setattr(
        svc, "cleanup_failed_container_creation", AsyncMock(side_effect=lambda **kw: order.append("cleanup"))
    )

    async def probe_ended():
        order.append("probe ended")

    with pytest.raises(ds_module._CreateCancelledByDelete):
        await svc._abort_if_cancelled_by_delete(Mock(), payload, {}, probe_ended)
    assert order == ["probe ended", "cleanup"]

    order.clear()
    restore.reset_mock()

    async def session_taken():
        raise ds_module.SshSessionMayStillBeTakenError("close not confirmed")

    with pytest.raises(ds_module.SshSessionMayStillBeTakenError):
        await svc._abort_if_cancelled_by_delete(Mock(), payload, {}, session_taken)
    assert order == []
    restore.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_probe_that_may_still_hold_the_session_stops_the_create_before_the_filler_removal(svc_fixture, monkeypatch):
    """Review on lium-io#2364: the filler removal at SSH connect is irreversible. An early probe whose channel close is
    not confirmed stops the customer create before that removal, so the node keeps its filler."""
    svc = svc_fixture
    _wire_customer_create_over_the_host(svc, monkeypatch, probe=_probe_with_containers("filler_x"))

    async def probe_close_not_confirmed(*args, **kwargs):
        await asyncio.sleep(0.05)  # still running when the removal would start
        raise ds_module.SshSessionMayStillBeTakenError("close not confirmed")

    svc.probe_prerun_host = AsyncMock(side_effect=probe_close_not_confirmed)
    svc.remove_fillers_at_ssh_connect = AsyncMock(return_value=None)

    result = await asyncio.wait_for(
        _run_create_container(svc, _deploy_payload(active_volume_names=["volume_keep"])), timeout=5
    )

    assert result.failure_step == "prerun_host_probe"
    svc.remove_fillers_at_ssh_connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_pull_keeps_the_filler_until_the_probe_after_it_passes(svc_fixture, monkeypatch):
    """Review on lium-io#2364: a create that pulls the image re-runs the prerun probe after the pull. The filler stays
    until that probe has passed, so a probe whose channel close is not confirmed fails the create with the filler kept."""
    svc = svc_fixture
    _wire_customer_create_over_the_host(svc, monkeypatch, probe=_probe_with_containers("filler_x"), image_present=False)
    probes = 0

    async def second_probe_close_not_confirmed(*args, **kwargs):
        nonlocal probes
        probes += 1
        if probes == 1:
            return _probe_with_containers("filler_x")
        raise ds_module.SshSessionMayStillBeTakenError("close not confirmed")

    svc.probe_prerun_host = AsyncMock(side_effect=second_probe_close_not_confirmed)
    svc.remove_fillers_at_ssh_connect = AsyncMock(return_value=None)

    result = await asyncio.wait_for(
        _run_create_container(svc, _deploy_payload(active_volume_names=["volume_keep"])), timeout=5
    )

    assert probes == 2
    assert result.failure_step == "prerun_host_probe"
    svc.remove_fillers_at_ssh_connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_delete_while_the_early_probes_settle_keeps_the_filler(svc_fixture, monkeypatch):
    """Review on lium-io#2364: the probe wait before the filler removal can outlast the first delete check. A delete
    that arrives during it ends the customer create before the irreversible removal starts."""
    svc = svc_fixture
    _wire_customer_create_over_the_host(svc, monkeypatch, probe=_probe_with_containers("filler_x"))
    deleted = False

    async def probe_while_the_delete_arrives(*args, **kwargs):
        nonlocal deleted
        await asyncio.sleep(0.05)
        deleted = True
        return _probe_with_containers("filler_x")

    svc.probe_prerun_host = AsyncMock(side_effect=probe_while_the_delete_arrives)
    svc.remove_fillers_at_ssh_connect = AsyncMock(return_value=None)
    monkeypatch.setattr(ds_module.inflight_creates, "is_cancelled", lambda pod_id: deleted)

    await asyncio.wait_for(
        _run_create_container(svc, _deploy_payload(active_volume_names=["volume_keep"])), timeout=5
    )

    assert deleted
    svc.remove_fillers_at_ssh_connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_pull_waits_for_the_discarded_early_probe_and_stops_if_it_may_still_hold_the_session(
    svc_fixture, monkeypatch
):
    # MaxSessions=1: with the image to pull, the early probe is discarded; the fallback probe must not open a
    # channel beside it, and an early probe whose close is unconfirmed stops the create before any cleanup
    svc = svc_fixture
    _wire_early_probes(svc, monkeypatch, image_present=False)
    running: list[int] = []

    async def early_probe_then_unconfirmed_close(*args, **kwargs):
        assert not running, "the fallback probe started while the early probe still held the session"
        running.append(1)
        await asyncio.sleep(0.2)
        running.pop()
        raise SshSessionMayStillBeTakenError("close not confirmed")

    svc.probe_prerun_host = AsyncMock(side_effect=early_probe_then_unconfirmed_close)
    svc.clean_existing_containers = AsyncMock()

    result = await _run_create_container(svc, _deploy_payload())

    assert type(result).__name__ == "FailedContainerRequest", getattr(result, "msg", "")
    assert svc.probe_prerun_host.await_count == 1
    svc.clean_existing_containers.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_delete_during_a_pulls_fallback_probe_stops_the_create_before_the_cleanup(svc_fixture, monkeypatch):
    # every irreversible step re-checks the delete right before it: a pull's cleanup too, not only the filler removal
    svc = svc_fixture
    _wire_early_probes(svc, monkeypatch, image_present=False)
    deleted = False
    probes = 0

    async def fallback_probe_while_the_delete_arrives(*args, **kwargs):
        nonlocal deleted, probes
        probes += 1
        if probes == 2:
            deleted = True
        return _probe_with_containers("filler_x")

    svc.probe_prerun_host = AsyncMock(side_effect=fallback_probe_while_the_delete_arrives)
    svc.clean_existing_containers = AsyncMock(return_value=[])
    monkeypatch.setattr(ds_module.inflight_creates, "is_cancelled", lambda pod_id: deleted)

    await asyncio.wait_for(_run_create_container(svc, _deploy_payload()), timeout=5)

    assert deleted
    svc.clean_existing_containers.assert_not_awaited()


def test_the_label_read_names_a_missing_image_config_instead_of_failing_the_template():
    # a null Config (a half-finished pull) made `index .Config.Labels` a template error; it must not read as "no label"
    command = image_label_command("img:1", "lium.volume_encryption.enable")
    assert (
        "{{with .Config}}{{index .Labels \"lium.volume_encryption.enable\"}}"
        f"{{{{else}}}}{IMAGE_CONFIG_MISSING}{{{{end}}}}"
    ) in command
    assert ".Config.Labels" not in command
