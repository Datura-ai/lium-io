"""An image-declared VOLUME never becomes an uncapped anonymous volume beside a size-capped pod (ticket-1463)."""

import pytest
from payload_models.payloads import ContainerCreateRequest, CustomOptions
from services.docker_service import _parse_volume_size_to_bytes
from services.rental_docker_sdk import GpuDockerConfig, _build_host_config_kwargs

from tests.test_deploy_optimizations import svc  # noqa: F401  (pytest fixture)


def _kwargs(docker_service, image_volumes, storage=40, sysbox=False, driver="vloopback:v2", path="/root"):
    payload = ContainerCreateRequest(
        miner_hotkey="hk", executor_id="ex", pod_id="pod", docker_image="img", gpu_uuids=["g0"], is_sysbox=sysbox
    )
    spec = docker_service._build_rental_container_run_spec(
        payload=payload,
        container_name="pod_test",
        custom_options=CustomOptions(),
        port_maps=[(22, 30022, 40022)],
        local_volume="volume_pod",
        local_volume_path=path,
        encrypted_local_volume=False,
        external_volume_name=None,
        gpu_devices=GpuDockerConfig(),
        effective_storage_limit_gb=storage,
        cpu_count=None,
        docker_data_volume_driver=driver,
        image_volume_targets=tuple(image_volumes),
    )
    return _build_host_config_kwargs(spec)


def _caps(kwargs):
    return {m["Target"]: m["VolumeOptions"]["DriverConfig"]["Options"]["size"] for m in kwargs.get("mounts") or ()}


def _total_bytes(kwargs):
    sizes = [*_caps(kwargs).values(), kwargs["storage_opt"]["size"]]
    return sum(_parse_volume_size_to_bytes(size) for size in sizes)


def test_unmounted_image_volume_gets_a_capped_mount_inside_the_allowance(svc):  # noqa: F811
    kwargs = _kwargs(svc, ["/lium-fill"])
    assert _caps(kwargs) == {"/lium-fill": "20g"}
    assert _total_bytes(kwargs) == 40 * 1024**3


@pytest.mark.parametrize("sysbox", [False, True])
def test_many_image_volumes_never_multiply_the_allowance(svc, sysbox):  # noqa: F811
    kwargs = _kwargs(svc, ["/a", "/b/", "/c"], sysbox=sysbox)
    expected = {"/a", "/b", "/c"} | ({"/var/lib/docker"} if sysbox else set())
    assert set(_caps(kwargs)) == expected
    assert _total_bytes(kwargs) <= 40 * 1024**3


def test_occupied_paths_get_no_duplicate_mount(svc):  # noqa: F811
    # /root is the workspace bind and /var/lib/docker the sysbox inner-Docker volume
    kwargs = _kwargs(svc, ["/root/", "/var/lib/docker"], sysbox=True)
    assert _caps(kwargs) == {"/var/lib/docker": "20g"}
    assert kwargs["binds"] == ["volume_pod:/root:rw"]


def test_no_image_volume_keeps_the_whole_allowance_on_the_writable_layer(svc):  # noqa: F811
    kwargs = _kwargs(svc, [])
    assert "mounts" not in kwargs and kwargs["storage_opt"]["size"] == "40g"


def test_an_image_volume_that_cannot_be_capped_refuses_the_create(svc):  # noqa: F811
    with pytest.raises(RuntimeError, match="/lium-fill"):
        _kwargs(svc, ["/lium-fill"], driver=None)


def test_a_node_without_storage_caps_is_left_as_it_is(svc):  # noqa: F811
    # storage-opt unsupported: nothing on the pod is capped, so there is no allowance to bypass
    assert "mounts" not in _kwargs(svc, ["/lium-fill"], storage=None)
