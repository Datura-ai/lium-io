"""An image-declared VOLUME never becomes an uncapped anonymous volume beside a size-capped pod (ticket-1463): it is
a directory of the pod's own workspace volume, and the build of a custom Dockerfile writes only inside a capped
volume."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from payload_models.payloads import ContainerCreateRequest, CustomOptions
from services.docker_service import (
    IMAGE_VOLUME_UNSUPPORTED_SENTENCE,
    RequestedCapabilityUnavailable,
    image_volume_subpath,
)
from services.image_flatten import image_flatten_changes
from services.rental_docker_sdk import (
    ContainerRunSpec,
    GpuDockerConfig,
    RentalDockerSdkClient,
    UnplannedContainerVolume,
    VolumeMount,
    _build_host_config_kwargs,
    unplanned_volume_targets,
)

from tests.test_custom_dockerfile_build import _base_payload, _make_dind_ssh, _make_esl
from tests.test_deploy_optimizations import svc  # noqa: F401  (pytest fixture)


def _spec(docker_service, image_volumes, storage=40, sysbox=False, subpath=True, path="/root"):
    payload = ContainerCreateRequest(
        miner_hotkey="hk", executor_id="ex", pod_id="pod", docker_image="img", gpu_uuids=["g0"], is_sysbox=sysbox
    )
    return docker_service._build_rental_container_run_spec(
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
        docker_data_volume_driver="vloopback:v2",
        image_volume_targets=tuple(image_volumes),
        volume_subpath=subpath,
    )


def _subpath_mounts(kwargs):
    return {
        m["Target"]: (m["Source"], m["VolumeOptions"]["Subpath"])
        for m in kwargs.get("mounts") or ()
        if "Subpath" in (m.get("VolumeOptions") or {})
    }


def test_an_uncovered_image_volume_is_a_directory_of_the_pods_own_volume(svc):  # noqa: F811
    kwargs = _build_host_config_kwargs(_spec(svc, ["/lium-fill"]))
    assert _subpath_mounts(kwargs) == {"/lium-fill": ("volume_pod", ".lium-image-volumes/lium-fill")}
    assert kwargs["binds"] == ["volume_pod:/root:rw"]
    assert kwargs["storage_opt"] == {"size": "40g"}  # the writable layer keeps the whole allowance


@pytest.mark.parametrize("sysbox", [False, True])
def test_many_image_volumes_add_no_disk_to_the_allowance(svc, sysbox):  # noqa: F811
    plain = _build_host_config_kwargs(_spec(svc, [], sysbox=sysbox))
    many = _build_host_config_kwargs(_spec(svc, ["/a", "/b/", "/c"], sysbox=sysbox))
    assert set(_subpath_mounts(many)) == {"/a", "/b", "/c"}
    # the same sized volumes and the same layer cap as without them: the paths share the workspace volume's cap
    sized = [m for m in many["mounts"] if "DriverConfig" in (m.get("VolumeOptions") or {})]
    assert sized == (plain.get("mounts") or [])
    assert many["storage_opt"] == plain["storage_opt"]


def test_occupied_paths_get_no_second_mount(svc):  # noqa: F811
    # /root is the workspace and /var/lib/docker the sysbox inner-Docker volume
    kwargs = _build_host_config_kwargs(_spec(svc, ["/root/", "/var/lib/docker"], sysbox=True))
    assert _subpath_mounts(kwargs) == {}
    assert [m["Target"] for m in kwargs["mounts"]] == ["/var/lib/docker"]


def test_no_image_volume_changes_nothing(svc):  # noqa: F811
    kwargs = _build_host_config_kwargs(_spec(svc, []))
    assert "mounts" not in kwargs and kwargs["storage_opt"] == {"size": "40g"}


def test_a_docker_without_subpaths_refuses_the_create_with_fixed_text(svc):  # noqa: F811
    with pytest.raises(RequestedCapabilityUnavailable) as refused:
        _spec(svc, ["/lium-fill-gpu-xid-79"], subpath=False)
    assert str(refused.value) == IMAGE_VOLUME_UNSUPPORTED_SENTENCE  # no image path in the text


def test_only_a_capped_pod_checks_its_created_container(svc):  # noqa: F811
    assert _spec(svc, []).refuse_unplanned_volumes is True
    assert _spec(svc, [], storage=None).refuse_unplanned_volumes is False


@pytest.mark.parametrize(
    ("target", "subpath"),
    [("/lium-fill", ".lium-image-volumes/lium-fill"), ("/b/", ".lium-image-volumes/b"),
     ("//x/../y", ".lium-image-volumes/y"), ("/var/lib/postgresql/data", ".lium-image-volumes/var/lib/postgresql/data")],
)
def test_image_volume_subpath_stays_under_its_directory(target, subpath):
    assert image_volume_subpath(target) == subpath


def test_a_flattened_image_declares_the_same_volumes_the_spec_covers(svc):  # noqa: F811
    # the one-layer copy (sysbox, many layers) re-declares the original's VOLUME paths, and its retry keeps the spec
    assert 'VOLUME ["/lium-fill", "/root"]' in image_flatten_changes({"Volumes": {"/lium-fill": {}, "/root": {}}})
    spec = _spec(svc, ["/lium-fill", "/root"])
    flat_container = {"Mounts": [
        {"Type": "volume", "Name": "volume_pod", "Destination": "/root"},
        {"Type": "volume", "Name": "volume_pod", "Destination": "/lium-fill"},
    ]}
    assert unplanned_volume_targets(spec, flat_container) == []


def test_an_anonymous_volume_the_spec_did_not_plan_is_found(svc):  # noqa: F811
    spec = _spec(svc, [])  # the image read saw no VOLUME; the tag then moved to one that declares /lium-fill
    container = {"Mounts": [
        {"Type": "volume", "Name": "volume_pod", "Destination": "/root"},
        {"Type": "volume", "Name": "0" * 64, "Destination": "/lium-fill"},
        {"Type": "bind", "Source": "/run/x.sock", "Destination": "/run/x.sock"},
    ]}
    assert unplanned_volume_targets(spec, container) == ["/lium-fill"]


class _Api:
    api_version = "1.47"

    def __init__(self, mounts):
        self.mounts, self.started = mounts, []

    def create_host_config(self, **kwargs):
        return kwargs

    def create_container(self, **kwargs):
        return {"Id": "cid"}

    def inspect_container(self, name):
        return {"Id": "cid", "Mounts": self.mounts}

    def start(self, container):
        self.started.append(container)


def test_a_created_container_with_an_unplanned_volume_is_never_started():
    spec = ContainerRunSpec(image="img", name="pod_a", volumes=(VolumeMount("volume_pod", "/root"),),
                            refuse_unplanned_volumes=True)
    api = _Api([{"Type": "volume", "Name": "0" * 64, "Destination": "/lium-fill"}])
    with pytest.raises(UnplannedContainerVolume) as refused:
        RentalDockerSdkClient(api)._run_container_sync(spec)
    assert api.started == [] and refused.value.container_id == "cid"  # the failure path removes it by ID
    assert "/lium-fill" not in str(refused.value)

    api = _Api([{"Type": "volume", "Name": "volume_pod", "Destination": "/root"}])
    assert RentalDockerSdkClient(api)._run_container_sync(spec) == "cid" and api.started == ["cid"]


@pytest.mark.parametrize(("version", "supported"), [("1.45", True), ("1.47", True), ("1.44", False), ("x", False)])
def test_volume_subpath_needs_api_1_45(version, supported):
    assert RentalDockerSdkClient(SimpleNamespace(api_version=version)).supports_volume_subpath() is supported


@pytest.mark.asyncio
@pytest.mark.parametrize(("storage", "mount"), [
    (1, "--mount type=volume,dst=/var/lib/docker,volume-driver=vloopback:v2,volume-opt=size=3g,volume-opt=sparse=true "),
    (None, None),
])
async def test_a_custom_dockerfile_build_writes_only_inside_the_pods_ordered_disk(svc, monkeypatch, storage, mount):  # noqa: F811
    # the build container's /var/lib/docker (the DinD image's VOLUME) took host disk with no size; it is one sparse
    # volume of the pod's whole order (1 GiB layer + 2 GiB volume here), and the build log is on it
    ssh_client = _make_dind_ssh()
    monkeypatch.setattr(svc, "execute_and_stream_logs", _make_esl())
    monkeypatch.setattr(svc, "stream_log", AsyncMock())
    monkeypatch.setattr(svc, "_pick_loopback_driver_for_new_volume", AsyncMock(return_value="vloopback:v2"))
    payload = _base_payload(dockerfile_content='FROM ubuntu:24.04\nVOLUME ["/lium-fill"]\n')
    payload = payload.model_copy(update={"storage_limit_gb": storage})

    await svc._custom_build_image(ssh_client=ssh_client, payload=payload, log_tag="t", default_extra={})

    run_dind = next(c for c in ssh_client.calls if "run -d --runtime=sysbox-runc" in c)
    if mount:
        assert mount in run_dind
    else:  # the node caps no pod at all: nothing to size it to
        assert "--mount" not in run_dind
