"""An image-declared VOLUME never becomes an uncapped anonymous volume beside a size-capped pod (ticket-1463): it is
a directory of the pod's own workspace volume, and the build of a custom Dockerfile writes only inside a capped
volume."""

import csv
import shlex
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import services.docker_service as docker_service_module
from ssh_channel_double import create_process_answering_through
from payload_models.payloads import ContainerCreateRequest, CustomOptions
from services.docker_service import (
    IMAGE_VOLUME_ENCRYPTED_SENTENCE,
    IMAGE_VOLUME_UNSUPPORTED_SENTENCE,
    NoUsableLoopbackPluginError,
    RequestedCapabilityUnavailable,
    image_volume_subpath,
)
from services.image_flatten import image_flatten_changes
from services.rental_docker_sdk import (
    ContainerRunSpec,
    GpuDockerConfig,
    ImageFilesUnderTmpfs,
    ImageVolumePathUnreadable,
    RentalDockerOperationError,
    RentalDockerSdkClient,
    RentalDockerTransportError,
    UnplannedContainerVolume,
    VolumeMount,
    _build_host_config_kwargs,
    unplanned_volume_targets,
)

from tests.test_custom_dockerfile_build import _base_payload, _make_dind_ssh, _make_esl
from tests.test_deploy_optimizations import svc  # noqa: F401  (pytest fixture)


def _spec(docker_service, image_volumes, storage=40, sysbox=False, subpath=True, path="/root", encrypted=False):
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
        encrypted_local_volume=encrypted,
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
    assert _subpath_mounts(kwargs) == {"/lium-fill": ("volume_pod", image_volume_subpath("/lium-fill"))}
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


@pytest.mark.parametrize("targets", [["/lium-fill"], ["/root/cache", "/rootfs"], ["/data", "/root/x"]])
def test_an_encrypted_pod_refuses_an_image_volume_outside_its_encrypted_tree(svc, targets):  # noqa: F811
    # only the workspace path is decrypted: a path elsewhere would hold the renter's data unencrypted, unbacked up
    with pytest.raises(RequestedCapabilityUnavailable) as refused:
        _spec(svc, targets, encrypted=True)
    assert str(refused.value) == IMAGE_VOLUME_ENCRYPTED_SENTENCE  # no image path in the text


def test_an_encrypted_pod_keeps_image_volumes_inside_its_encrypted_tree(svc):  # noqa: F811
    # no mount from the cipher volume: what the entrypoint wrote there before the gocryptfs mount would sit unencrypted
    # under /lium-cipher. A tmpfs (no disk, no anonymous volume) holds the path until the decrypted mount covers it.
    spec = _spec(svc, ["/root", "/root/cache"], encrypted=True, subpath=False)
    kwargs = _build_host_config_kwargs(spec)
    assert _subpath_mounts(kwargs) == {}
    assert kwargs["binds"] == ["volume_pod:/lium-cipher:rw"]
    assert kwargs["tmpfs"] == {"/root": "exec", "/root/cache": "exec"}
    tmpfs = [{"Type": "tmpfs", "Destination": target} for target in ("/root", "/root/cache")]
    assert unplanned_volume_targets(spec, {"Mounts": tmpfs}) == []


def test_the_image_volumes_become_directories_of_the_decrypted_tree_and_a_kept_one_stays_as_it_is(tmp_path):
    plain = tmp_path / "root"
    (plain / "cache").mkdir(parents=True)
    (plain / "cache" / "kept").write_text("renter data")
    (plain / "cache").chmod(0o750)
    mounts = tmp_path / "mounts"
    mounts.write_text(
        f"tmpfs {plain}/cache tmpfs rw 0 0\n"
        f"tmpfs {plain}/a\\040b/c tmpfs rw 0 0\n"
        f"tmpfs {plain} tmpfs rw 0 0\n"  # the workspace itself
        f"tmpfs {plain}x/y tmpfs rw 0 0\n"  # a sibling sharing the prefix
        f"/dev/sda1 {plain}/disk ext4 rw 0 0\n"
        "tmpfs /dev/shm tmpfs rw 0 0\n"
    )
    script = docker_service_module._image_volume_dirs_in_decrypted_tree(str(plain), str(mounts))
    subprocess.run(["sh", "-ec", script], check=True)
    made = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*") if p.is_dir())
    assert made == ["root", "root/a b", "root/a b/c", "root/cache"]
    assert (plain / "cache" / "kept").read_text() == "renter data" and (plain / "cache").stat().st_mode & 0o777 == 0o750
    # made by the image's user after the grant (_grant_workspace_to_container_user), never by the root mount script
    mount_script = docker_service_module._build_gocryptfs_setup_and_mount_script(
        "/root", pad_hex="00", wrapped_hex="00", pad_var="a", wrapped_var="b", passfile_path="/p"
    )
    assert "tmpfs" not in mount_script and "chown" not in mount_script


def test_a_path_that_cannot_be_made_fails_the_script(tmp_path):
    plain = tmp_path / "root"
    plain.mkdir()
    (plain / "file").write_text("")
    mounts = tmp_path / "mounts"
    mounts.write_text(f"tmpfs {plain}/file/sub tmpfs rw 0 0\n")
    script = docker_service_module._image_volume_dirs_in_decrypted_tree(str(plain), str(mounts))
    assert subprocess.run(["sh", "-ec", script], capture_output=True).returncode != 0


def test_only_a_capped_pod_checks_its_created_container(svc):  # noqa: F811
    assert _spec(svc, []).refuse_unplanned_volumes is True
    assert _spec(svc, [], storage=None).refuse_unplanned_volumes is False


@pytest.mark.parametrize(("target", "same_as"), [("/b/", "/b"), ("//x/../y", "/y"), ("y", "/y")])
def test_image_volume_subpath_is_one_directory_per_normalized_path(target, same_as):
    subpath = image_volume_subpath(target)
    assert subpath == image_volume_subpath(same_as)
    assert subpath.startswith(".lium-image-volumes/") and ".." not in subpath


@pytest.mark.parametrize("target", ["/data", "/root/.aws", "/srv/a b,c"])
def test_image_volume_subpath_keeps_the_path_below_its_hash(target):
    top, digest, path = image_volume_subpath(target).split("/", 2)
    assert (top, len(digest), "/" + path) == (".lium-image-volumes", 64, target)


def test_image_volume_subpath_of_the_root_has_no_trailing_slash():
    assert not image_volume_subpath("/").endswith("/")


def test_a_nested_pair_gets_sibling_directories(svc):  # noqa: F811
    # Docker seeds an image's files only into an empty mount source: the child must not sit inside the parent's
    mounts = _subpath_mounts(_build_host_config_kwargs(_spec(svc, ["/data", "/data/cache"])))
    parent, child = mounts["/data"][1], mounts["/data/cache"][1]
    assert parent.split("/")[1] != child.split("/")[1]
    assert not child.startswith(parent + "/")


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

    def __init__(self, mounts, image=None):
        self.mounts, self.started, self.create_calls, self.image = mounts, [], [], image

    def inspect_image(self, image):
        return self.image

    def create_host_config(self, **kwargs):
        return kwargs

    def create_container(self, **kwargs):
        self.create_calls.append(kwargs)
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


@pytest.mark.asyncio
async def test_the_create_runs_the_image_whose_volumes_were_read():
    # one inspection gives the Id and the paths; a tag moved after it cannot change what the create runs
    inspected_image_id = "sha256:" + "2" * 64
    api = _Api([{"Type": "volume", "Name": "volume_pod", "Destination": "/root"}],
               image={"Id": inspected_image_id, "Config": {"Volumes": {"//lium-fill/": {}, "/lium-fill": {}}}})
    client = RentalDockerSdkClient(api)
    image_id, targets = await client.image_volume_targets(image="repo:tag")
    assert (image_id, targets) == (inspected_image_id, ("/lium-fill",))
    spec = ContainerRunSpec(image=image_id, name="pod_a", volumes=(VolumeMount("volume_pod", "/root"),))
    client._run_container_sync(spec)
    assert api.create_calls[0]["image"] == inspected_image_id


@pytest.mark.asyncio
@pytest.mark.parametrize("helper", ["mkdir", "seed"])
async def test_the_volume_dirs_helper_repairs_a_stale_mount_and_retries_once(svc, helper):  # noqa: F811
    events = []
    stale = " ".join(docker_service_module._VLOOPBACK_MOUNT_ERROR_PHRASES)

    class _Ssh:
        def __init__(self):
            self.create_process = create_process_answering_through(self.run)

        async def run(self, command, **kwargs):
            if "docker rm -fv" in command:
                events.append("cleanup")
                return SimpleNamespace(exit_status=0)
            ok = "repair" in events
            events.append("ok" if ok else "stale")
            return SimpleNamespace(exit_status=0 if ok else 1, stdout="", stderr="" if ok else stale)

    async def repair(ssh_client, volume, extra):
        events.append("repair")
        return True

    svc.repair_stale_vloopback_mountpoint = repair
    if helper == "mkdir":
        volume = VolumeMount("volume_pod", "/data", subpath=image_volume_subpath("/data"))
        await svc._make_image_volume_dirs(_Ssh(), "volume_pod", (volume,), "sha256:abc", ("/data",), "pod_x", {})
        assert events == ["stale", "repair", "ok"]
    else:
        await svc._seed_fresh_workspace(_Ssh(), "volume_pod", "/root", "sha256:abc", ("/data",), "pod_x", {})
        assert events == ["stale", "repair", "cleanup", "ok", "cleanup"]


@pytest.mark.asyncio
async def test_a_cut_off_copy_of_the_images_files_never_counts_as_the_volumes_data(svc, tmp_path):  # noqa: F811
    targets = ("/data", '/a "b", c')
    volumes = tuple(VolumeMount("volume_pod", t, subpath=image_volume_subpath(t)) for t in targets)
    creates, cut_off = [], True

    async def run(command, **kwargs):
        argv = shlex.split(command)
        if "create" in argv:
            creates.append(command)
            for option in [argv[i + 1] for i, word in enumerate(argv) if word == "--mount"]:
                [fields] = csv.reader([option])
                if "volume-nocopy" in fields:
                    continue
                _, source, target, subpath = fields
                assert source == "src=volume_pod"
                into = tmp_path / subpath.removeprefix("volume-subpath=")
                (into / "first").write_text(target)
                if cut_off:
                    return SimpleNamespace(exit_status=1, stdout="", stderr="cut off")
                (into / "second").write_text(target)
        elif "-c" in argv and "docker rm" not in command:
            script, arguments = argv[argv.index("-c") + 1], argv[argv.index("-c") + 2:]
            done = subprocess.run(["sh", "-c", script.replace("/v/", f"{tmp_path}/"), *arguments], capture_output=True, text=True)
            return SimpleNamespace(exit_status=done.returncode, stdout=done.stdout, stderr=done.stderr)
        return SimpleNamespace(exit_status=0, stdout="", stderr="")

    ssh = SimpleNamespace(run=run, create_process=create_process_answering_through(run))

    async def make():
        await svc._make_image_volume_dirs(ssh, "volume_pod", volumes, "sha256:abc", (*targets, "/root"), "pod_x", {})

    with pytest.raises(RuntimeError):
        await make()
    assert not any((tmp_path / volume.subpath).exists() for volume in volumes)

    cut_off = False
    await make()
    for volume in volumes:
        files = sorted((tmp_path / volume.subpath).iterdir())
        assert [(f.name, f.read_text()) for f in files] == [(n, f"dst={volume.target}") for n in ("first", "second")]
        files[0].unlink()  # the renter's own change
    await make()
    assert len(creates) == 2  # a directory that is there is the renter's
    assert not any((tmp_path / volume.subpath / "first").exists() for volume in volumes)

    # the renter deleted one path through the workspace; its <hash> directory and what else is in it stays
    gone, kept = (tmp_path / volume.subpath for volume in volumes)
    shutil.rmtree(gone)
    (gone.parent / "renters").write_text("mine")
    await make()
    assert len(creates) == 3 and "/data" in creates[-1]
    assert sorted(f.name for f in gone.iterdir()) == ["first", "second"]
    assert (gone.parent / "renters").read_text() == "mine"
    assert not (kept / "first").exists()
    assert not list((tmp_path / docker_service_module.IMAGE_VOLUMES_DIR).glob("*.new"))


@pytest.mark.asyncio
@pytest.mark.parametrize("drops", [1, 2])
@pytest.mark.parametrize(("read", "answer"), [
    ("image_volume_targets", ("sha256:" + "2" * 64, ("/data",))),
    ("image_environment", {"node.name": "a"}),
    ("image_default_command", (("/entry.sh",), ("serve",))),
])
async def test_an_image_read_retries_once_after_a_dropped_ssh_session(drops, read, answer):
    config = {"Volumes": {"/data": {}}, "Env": ["node.name=a"], "Entrypoint": ["/entry.sh"], "Cmd": ["serve"]}
    image = {"Id": "sha256:" + "2" * 64, "Config": config}
    reads, reopened = [], []

    def inspect_image(name):
        reads.append(name)
        if len(reads) <= drops:
            raise EOFError
        return image

    adapter = SimpleNamespace(reopen_transport=lambda: reopened.append(True))
    client = RentalDockerSdkClient(SimpleNamespace(inspect_image=inspect_image, _custom_adapter=adapter))
    if drops == 1:
        assert await getattr(client, read)(image="repo:tag") == answer
    else:
        with pytest.raises(RentalDockerTransportError):  # named as the connection's failure, not the image's
            await getattr(client, read)(image="repo:tag")
    assert len(reads) == 2 and reopened == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize(("env", "read"), [(None, {}), (["PATH=/bin", "node.name=a=b"], {"PATH": "/bin", "node.name": "a=b"})])
async def test_the_images_own_variables_are_read(env, read):
    client = RentalDockerSdkClient(_Api([], image={"Config": {"Env": env}}))
    assert await client.image_environment(image="repo:tag") == read


@pytest.mark.asyncio
async def test_an_image_inspection_without_an_id_is_refused():
    with pytest.raises(RentalDockerOperationError):
        await RentalDockerSdkClient(_Api([], image={"Config": {}})).image_volume_targets(image="repo:tag")


@pytest.mark.parametrize(("version", "supported"), [("1.45", True), ("1.47", True), ("1.44", False), ("x", False)])
def test_volume_subpath_needs_api_1_45(version, supported):
    assert RentalDockerSdkClient(SimpleNamespace(api_version=version)).supports_volume_subpath() is supported


@pytest.mark.asyncio
@pytest.mark.parametrize(("storage", "volume", "mount"), [
    # `docker save` stages its copy in the inner dockerd's temp dir: a second volume, so a built image that fills the
    # first still exports (data, scratch GiB)
    (1, 2, (3, 3)),
    # one sparse file stops at ext4's 16 TiB: the build volume is clamped like the pod's own volume
    (8191, 16383, (16383, 16383)),
    (None, 2, None),
    # no usable loopback plugin on the node: a host fault at volume_creation, not the renter's build
    (1, 2, NoUsableLoopbackPluginError),
])
async def test_a_custom_dockerfile_build_writes_only_inside_the_pods_ordered_disk(svc, monkeypatch, storage, volume, mount):  # noqa: F811,E501
    # the build container's /var/lib/docker (the DinD image's VOLUME) took host disk with no size; it is one sparse
    # volume of the pod's whole order (1 GiB layer + 2 GiB volume here), and the build log is on it
    ssh_client = _make_dind_ssh()
    monkeypatch.setattr(svc, "execute_and_stream_logs", _make_esl())
    monkeypatch.setattr(svc, "stream_log", AsyncMock())
    no_plugin = mount is NoUsableLoopbackPluginError
    pick = AsyncMock(side_effect=NoUsableLoopbackPluginError("setup failed", "vloopback:v3", {})) if no_plugin else (
        AsyncMock(return_value="vloopback:v2"))
    monkeypatch.setattr(svc, "_pick_loopback_driver_for_new_volume", pick)
    # a disk roomy enough that the measured size is the order's (an unmeasured node refuses the build)
    monkeypatch.setattr(svc, "get_docker_root_dir", AsyncMock(return_value="/var/lib/docker"))
    monkeypatch.setattr(svc, "_loopback_store_dir", AsyncMock(return_value="/var/lib/docker/plugins/p/rootfs/loopback"))
    monkeypatch.setattr(svc, "_get_fs_available_bytes", AsyncMock(return_value=128 * 1024**4))
    payload = _base_payload(dockerfile_content='FROM ubuntu:24.04\nVOLUME ["/lium-fill"]\n')
    payload = payload.model_copy(update={"storage_limit_gb": storage, "volume_limit_gb": volume})

    if no_plugin:
        # raised to create_container, which files it at volume_creation (test_custom_dockerfile_build)
        with pytest.raises(NoUsableLoopbackPluginError):
            await svc._custom_build_image(ssh_client=ssh_client, payload=payload, log_tag="t", default_extra={})
        return

    await svc._custom_build_image(ssh_client=ssh_client, payload=payload, log_tag="t", default_extra={})

    run_dind = next(c for c in ssh_client.calls if "run -d --runtime=sysbox-runc" in c)
    if mount:
        dind_name = svc._dind_container_name(payload.pod_id)
        assert docker_service_module.custom_build_storage_mount("vloopback:v2", *mount, dind_name) in run_dind
        # dockerd replaces its default tmp directory on startup unless explicitly configured.
        assert " --env DOCKER_TMPDIR=/var/lib/docker/tmp " in run_dind
        assert "dst=/var/lib/docker/tmp,volume-driver=vloopback:v2," in run_dind
    else:  # the node caps no pod at all: nothing to size it to
        assert "--mount" not in run_dind
        assert "DOCKER_TMPDIR" not in run_dind


_STUB_DOCKER = """#!/bin/sh
if [ "$1" = ps ] && [ "$3" = --filter ]; then I=${4#id=}; case " $GONE " in *" $I "*) ;; *) echo "$I";; esac; exit 0; fi
if [ "$1" = ps ]; then printf '%s\\n' $LISTED; exit 0; fi
RC=0
for I; do case " $LISTED " in *" $I "*) case " $GONE $BROKEN " in
  *" $I "*) echo "Error: No such object: $I" >&2; RC=1;; *) echo "/$I 10G 0 ";; esac;; esac; done
exit $RC
"""


def _grant_read(tmp_path, listed: str, gone: str = "", broken: str = ""):
    """The real grant read against a stub docker: `gone` ids fail inspect and leave the list (removed meanwhile),
    `broken` ids fail inspect and stay listed."""
    stub = tmp_path / "docker"
    stub.write_text(_STUB_DOCKER)
    stub.chmod(0o755)
    command = docker_service_module._WRITABLE_LAYERS_COMMAND.replace("/usr/bin/docker", str(stub))
    env = {"LISTED": listed, "GONE": gone, "BROKEN": broken, "PATH": "/usr/bin:/bin"}
    return subprocess.run(["sh", "-c", command], env=env, capture_output=True, text=True)


def test_a_container_removed_between_the_list_and_its_inspect_is_skipped_by_the_grant_read(tmp_path):
    # a short-lived scan container vanished between `docker ps` and `inspect --size`: the read exited non-zero and
    # the build export was refused as "pod grants unreadable"
    read = _grant_read(tmp_path, "aaa bbb ccc", gone="bbb")
    assert read.returncode == 0 and read.stdout.splitlines() == ["/aaa 10G 0 ", "/ccc 10G 0 "]


def test_an_inspect_failure_of_a_container_still_listed_fails_the_grant_read(tmp_path):
    # its grant is unknown, not gone: the read fails rather than count it as nothing
    assert _grant_read(tmp_path, "aaa bbb", broken="bbb").returncode == 1


def _archive(*names):
    import io
    import tarfile

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name in names:
            info = tarfile.TarInfo(name.rstrip("@"))
            info.type = tarfile.REGTYPE if name.endswith(".txt") else tarfile.DIRTYPE
            if name.endswith("@"):  # a symlink: the archive of the path holds only the link, not what it points at
                info.type, info.linkname = tarfile.SYMTYPE, "/opt/models"
            archive.addfile(info, io.BytesIO(b"") if info.isfile() else None)
    data = buffer.getvalue()
    return [data[i : i + 700] for i in range(0, len(data), 700)]  # in chunks, as docker-py streams it


class _ArchiveApi(_Api):
    def __init__(self, archives):
        super().__init__([{"Type": "tmpfs", "Destination": "/root/cache"}])
        self.archives = archives
        # Docker cleans image destinations before matching the probe's tmpfs keys.
        self.image = {"Config": {"Volumes": {
            "//root/./cache/": {}, "/root/cache": {}, "/var//tmp/../lib/docker/": {},
        }}}
        self.removed = []

    def create_container(self, **kwargs):
        result = super().create_container(**kwargs)
        if kwargs.get("name") == "pod_a":
            return result
        assert kwargs["image"] == "sha256:abc"
        assert kwargs["host_config"] == {"tmpfs": {"/root/cache": "", "/var/lib/docker": ""}}
        assert not kwargs.get("volumes")
        return {"Id": "probe"}

    def remove_container(self, container, *, v):
        assert v and not self.started
        self.removed.append(container)

    def get_archive(self, container, path):
        assert container == "probe"  # inspecting the rental would open its DinD mount
        found = self.archives.get(path)
        if found is None:
            raise type("NotFound", (Exception,), {})()
        return iter(found), {}


@pytest.mark.parametrize(
    ("archive", "started"),
    [
        (None, True),
        (_archive("cache"), True),
        (_archive("cache", "cache/model.txt"), False),
        (_archive("cache@"), False),
        (_archive("cache.txt"), False),
    ],
    ids=[
        "no such path in the image",
        "an empty directory",
        "files the tmpfs would hide",
        "a symlink whose target the tmpfs would hide",
        "a file at the path",
    ],
)
def test_an_encrypted_pod_never_starts_over_image_files_its_tmpfs_would_hide(archive, started):
    spec = ContainerRunSpec(image="sha256:abc", name="pod_a", tmpfs=("/root/cache",),
                            volumes=(VolumeMount("dind", "/var/lib/docker"),), refuse_unplanned_volumes=True)
    api = _ArchiveApi({} if archive is None else {"/root/cache": archive})
    if started:
        assert RentalDockerSdkClient(api)._run_container_sync(spec) == "cid" and api.started == ["cid"]
    else:
        with pytest.raises(ImageFilesUnderTmpfs) as refused:
            RentalDockerSdkClient(api)._run_container_sync(spec)
        assert api.started == [] and refused.value.container_id == "cid"
    assert api.removed == ["probe"]


def test_invalid_relative_volume_never_creates_a_probe():
    api = _ArchiveApi({})
    api.image["Config"]["Volumes"] = {"relative/cache": {}}
    spec = ContainerRunSpec(image="sha256:abc", name="pod_a", tmpfs=("/root/cache",))
    with pytest.raises(RentalDockerOperationError, match="must be absolute"):
        RentalDockerSdkClient(api)._check_image_tmpfs_sync(spec)
    assert not api.create_calls


def test_archive_error_removes_probe_and_leaves_rental_unstarted(monkeypatch):
    api = _ArchiveApi({})

    def unavailable(container, path):
        raise RuntimeError("lstat /root/nvidia-container-cli: initialization error: archive unavailable")

    monkeypatch.setattr(api, "get_archive", unavailable)
    spec = ContainerRunSpec(image="sha256:abc", name="pod_a", tmpfs=("/root/cache",))
    with pytest.raises(ImageVolumePathUnreadable) as failed:
        RentalDockerSdkClient(api)._run_container_sync(spec)
    assert "nvidia" not in str(failed.value)  # the image's own text never reaches the backend's host-fault check
    assert api.removed == ["probe"]
    assert not api.started and failed.value.container_id == "cid"


def test_the_requested_image_name_rides_on_a_label_for_the_guards_that_read_it(svc):  # noqa: F811
    from services.const import LIUM_IMAGE_LABEL
    from services.task.checks.sysbox_upgrade import ENGY_IMAGE, PRECHECK_COMMAND

    assert _spec(svc, []).labels[LIUM_IMAGE_LABEL] == "img"  # the create itself runs the inspected image ID
    # the guard sees an Engy container created by its image ID through that label
    assert "{{json .Config.Labels}}" in PRECHECK_COMMAND and f"grep -q {ENGY_IMAGE}" in PRECHECK_COMMAND


@pytest.mark.asyncio
async def test_seed_removal_timeout_releases_the_channel(svc):  # noqa: F811
    ssh = AsyncMock()
    ssh.run.return_value = SimpleNamespace(exit_status=0)
    process = Mock(wait=AsyncMock(side_effect=TimeoutError), wait_closed=AsyncMock())
    ssh.create_process.return_value = process

    with pytest.raises(TimeoutError):
        await svc._seed_fresh_workspace(ssh, "volume_pod", "/root", "sha256:abc", ("/data",), "pod_x", {})

    command = ssh.create_process.await_args.args[0]
    assert command.startswith("timeout -k 5 ") and "docker rm -fv pod_x_seed" in command
    process.close.assert_called_once()
    process.wait_closed.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("persistent", [False, True])
async def test_seed_removal_retries_and_refuses_to_continue_if_still_held(svc, persistent):  # noqa: F811
    attempts = []

    class _Ssh:
        def __init__(self):
            self.create_process = create_process_answering_through(self.run)

        async def run(self, command, **kwargs):
            if "docker create" in command:
                return SimpleNamespace(exit_status=0)
            assert "docker rm -fv pod_x_seed" in command
            attempts.append(command)
            return SimpleNamespace(exit_status=int(persistent or len(attempts) == 1), stderr="busy")

    seed = svc._seed_fresh_workspace(_Ssh(), "volume_pod", "/root", "sha256:abc", ("/data",), "pod_x", {})
    if persistent:
        with pytest.raises(RuntimeError, match="seed"):
            await seed
    else:
        await seed
    assert len(attempts) == 2


@pytest.mark.asyncio
async def test_delete_reaps_only_created_seeds_for_the_workspace(svc):  # noqa: F811
    from services.storage_operations import remove_finished_helpers_mounting

    ssh = AsyncMock()
    ssh.run.return_value = SimpleNamespace(exit_status=0)
    ssh.create_process = create_process_answering_through(ssh.run)
    await svc._seed_fresh_workspace(ssh, "volume_pod", "/root", "sha256:abc", ("/data",), "pod_x", {})
    assert "--label lium.workspace-seed=volume_pod" in ssh.run.await_args_list[0].args[0]
    await remove_finished_helpers_mounting(ssh, "volume_pod")
    command = ssh.run.await_args.args[0]
    assert "--filter label=lium.workspace-seed=volume_pod" in command
    assert "--filter status=created" in command
    assert "docker rm -v " in command

    # All three created containers inherited the label. Simulate Docker's selection
    # and capture the actual rm arguments, including when cleanup redirects output.
    docker = """
    exec 3>&1
    docker() {
        if [ "$1" = rm ]; then echo "$@" >&3; return; fi
        echo expected_seed
        case " $* " in *" name=_seed$ "*) ;; *) echo unrelated_container ;; esac
        case " $* " in *" volume=volume_pod "*) ;; *) echo other_workspace_seed ;; esac
    }
    """
    result = subprocess.run(
        ["sh", "-c", docker + command.replace("/usr/bin/docker", "docker")],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.split() == ["rm", "-v", "expected_seed"]


@pytest.mark.parametrize("has_files", [True, False])
def test_probe_removal_retries_without_masking_refusal(monkeypatch, caplog, has_files):
    api = _ArchiveApi({})
    client = RentalDockerSdkClient(api)
    monkeypatch.setattr(client, "_image_has_files_at_sync", lambda *_: has_files)

    def remove(container, *, v):
        api.removed.append(container)
        if has_files or len(api.removed) == 1:
            raise RuntimeError("cannot remove probe")

    monkeypatch.setattr(api, "remove_container", remove)
    spec = ContainerRunSpec(image="sha256:abc", name="pod_a", tmpfs=("/root/cache",))
    if has_files:
        with pytest.raises(ImageFilesUnderTmpfs):
            client._check_image_tmpfs_sync(spec)
    else:
        client._check_image_tmpfs_sync(spec)
    assert api.removed == ["probe", "probe"]
    assert "probe" in caplog.text
