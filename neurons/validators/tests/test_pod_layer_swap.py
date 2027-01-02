"""miner_jobs/pod_layer_swap.py on plain directories with a fake Docker; the pod-layer-swap workflow proves it on real ones."""
import fcntl
import json
import os
import shlex
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from miner_jobs import pod_layer_swap as swap
from services import docker_service
from services.rental_docker_sdk import DriverVolumeMount, _mounts


@pytest.fixture
def host(tmp_path, monkeypatch):
    """Two overlay2 layers, A with a renter's file, and a Docker that knows A."""
    overlay = tmp_path / "overlay2"
    (overlay / "l").mkdir(parents=True)
    fake = SimpleNamespace(containers={}, sysbox=[], repairs=[], images={"sha256:image"}, start_error=None)

    def add(cid, name, config):
        layer = overlay / cid
        (layer / "diff").mkdir(parents=True)
        (layer / "link").write_text(f"LINK{cid}")
        (layer / "lower").write_text(f"l/INIT{cid}:l/IMAGE")
        (overlay / "l" / f"LINK{cid}").symlink_to(f"../{cid}/diff")
        fake.containers[cid] = {
            "Id": cid, "Name": f"/{name}", "Image": config["Image"], "Labels": config.get("Labels", {}),
            "State": {"Running": False, "Pid": 0}, "HostConfig": config["HostConfig"],
            "GraphDriver": {"Name": "overlay2", "Data": {"UpperDir": f"{layer}/diff"}},
        }
        return layer

    def docker(method, path, body=None, timeout=0, **query):
        kind, _, rest = path.lstrip("/").partition("/")
        if kind.startswith("v1"):
            add("bbbb", query["name"], body)
            return {"Id": "bbbb"}
        if kind == "info":
            return {"DockerRootDir": str(tmp_path)}
        if kind == "images":
            if rest.removesuffix("/json") not in fake.images:
                raise swap.DockerError(404, "No such image")
            return {}
        if rest == "json":
            token = json.loads(query["filters"])["label"][0].partition("=")[2] if "filters" in query else None
            return [{"Id": c, "Names": [i["Name"]]} for c, i in fake.containers.items()
                    if token is None or i["Labels"].get(swap.TOKEN_LABEL) == token]
        cid, _, action = rest.partition("/")
        info = fake.containers.get(cid)
        if info is None:
            raise swap.DockerError(404, "No such container")
        if method == "DELETE":
            swap.shutil.rmtree(overlay / cid)
            del fake.containers[cid]
        elif action == "rename":
            if f"/{query['name']}" in [c["Name"] for c in fake.containers.values()]:
                raise swap.DockerError(409, "name is already in use")
            info["Name"] = f"/{query['name']}"
        elif action == "update":
            info["HostConfig"]["RestartPolicy"] = body["RestartPolicy"]
        elif action == "start" and fake.start_error:
            raise fake.start_error
        elif action in ("start", "stop"):
            info["State"]["Running"] = action == "start"
        return info

    def on_host(command, *args, **_):
        if command == "python3":
            fake.repairs.append(args[-1])
        return SimpleNamespace(returncode=0, stdout="" if command == "env" else args[-1], stderr="")

    monkeypatch.setattr(swap, "HOST", "")
    monkeypatch.setattr(swap, "JOURNALS", str(tmp_path / "journals"))
    monkeypatch.setattr(swap, "docker", docker)
    monkeypatch.setattr(swap, "on_host", on_host)
    monkeypatch.setattr(swap, "open_in_sysbox", lambda: fake.sysbox.pop(0) if fake.sysbox else [])
    monkeypatch.setattr(swap.time, "sleep", lambda seconds: None)
    fake.config = {"Image": "ignored", "Labels": {swap.TOKEN_LABEL: "token"}, "HostConfig": {"Runtime": "sysbox-runc"}}
    fake.a = add("aaaa", "pod", {"Image": "sha256:image", "HostConfig": {
        "Runtime": "sysbox-runc", "RestartPolicy": {"Name": "unless-stopped"}, "StorageOpt": {"size": "1g"}}})
    fake.b = overlay / "bbbb"
    (fake.a / "diff/file").write_text("the renter's")
    fake.containers["aaaa"]["State"]["Running"] = True
    fake.journal = tmp_path / "journals/pod-id.json"
    return fake


STEPS = ("prepare", "park", "create", "exchange", "start")


def go(host, until):
    job = swap.LayerSwap("pod-id")
    arguments = {"prepare": (["pod"], "kept_", "token"), "park": ("pod__prev",), "create": ("1.44", host.config)}
    for step in STEPS[:STEPS.index(until) + 1]:
        getattr(job, step)(*arguments.get(step, ()))
    return job


def assert_pod(host, cid):
    assert list(host.containers) == [cid] and host.containers[cid]["Name"] == "/pod"
    assert host.containers[cid]["HostConfig"]["RestartPolicy"] == {"Name": "unless-stopped"}
    layer = {"aaaa": host.a, "bbbb": host.b}[cid]
    assert (layer / "diff/file").read_text() == "the renter's"
    assert (layer / "link").read_text() == f"LINK{cid}" and (layer / "lower").read_text() == f"l/INIT{cid}:l/IMAGE"
    assert not host.journal.exists()


def test_the_replacement_gets_the_files_and_only_then_the_name(host):
    job = go(host, "create")
    new = host.containers["bbbb"]
    assert new["Name"] == "/layer_swap_new_pod-id" and new["Image"] == "sha256:image"
    assert new["HostConfig"] == {
        "Runtime": "sysbox-runc", "RestartPolicy": {"Name": "no"}, "StorageOpt": {"size": "1g"}, "Mounts": [], "Binds": []}
    job.exchange()
    job.exchange()  # a repeated request must not swap them back
    job.start()
    assert job.commit() is None
    assert_pod(host, "bbbb")
    assert host.repairs == [f"{host.a}/diff"]


def test_the_replacement_gets_the_volumes_docker_made_for_the_image_and_no_other(host):
    docker_data, covered = "d" * 64, "c" * 64
    host.containers["aaaa"]["Mounts"] = [
        {"Type": "volume", "Name": docker_data, "Destination": "/var/lib/docker", "Source": f"/v/{docker_data}/_data"},
        {"Type": "volume", "Name": covered, "Destination": "/data", "Source": "/v/data/_data"},  # this recreate mounts something else there
        {"Type": "volume", "Name": "volume_pod", "Destination": "/root"},
        {"Type": "volume", "Name": "detached", "Destination": "/mnt"},  # the renter detaches it with this recreate
        {"Type": "bind", "Source": "/dev/fuse", "Destination": "/dev/fuse"},
    ]
    host.config["HostConfig"] |= {"Binds": ["volume_pod:/root:rw"], "Mounts": [{"Type": "volume", "Source": "other", "Target": "/data"}]}
    inside = [f"/v/{docker_data}/_data/overlay2"]  # Sysbox still gives its files their owners back after the stop
    host.sysbox = [[], inside, [], [], [], inside]
    go(host, "park")
    assert host.sysbox == [inside]
    swap.LayerSwap("pod-id").create("1.44", host.config)
    assert host.containers["bbbb"]["HostConfig"]["Binds"] == [
        "volume_pod:/root:rw", f"{docker_data}:/var/lib/docker:nocopy"]


def test_a_storage_limited_sysbox_pod_keeps_its_capped_docker_volume(host):
    data = "d" * 64
    host.containers["aaaa"]["Mounts"] = [
        {"Type": "volume", "Name": data, "Destination": "/var/lib/docker", "Source": "", "Driver": "vloopback:v2"}]  # as Docker reports it
    fresh = _mounts((DriverVolumeMount("/var/lib/docker", "vloopback:v3", {"size": "20g", "sparse": "true"}),
                     DriverVolumeMount("/new", "vloopback:v3", {"size": "1g"})), ())
    host.config["HostConfig"]["Mounts"] = fresh
    host.sysbox = [["/dev/null"], [f"/plugins/id/propagated-mount/{data}/files"], *[["/dev/null"]] * 4]
    go(host, "create")
    assert host.sysbox == [["/dev/null"]]  # three free reads after the busy one
    new = host.containers["bbbb"]["HostConfig"]
    assert new["Binds"] == [f"{data}:/var/lib/docker:nocopy"]
    assert new["Mounts"] == fresh[1:]  # A has no volume there, so the new one stays


@pytest.mark.parametrize("until", STEPS)
def test_an_undo_after_any_step_gives_the_pod_back(host, until):
    go(host, until)
    # the next process does it: the one that failed may be gone
    assert swap.LayerSwap("pod-id").recover() == {"pod": "aaaa"}
    assert_pod(host, "aaaa")
    assert not host.b.exists() or until in ("prepare", "park")
    if until in ("exchange", "start"):
        assert host.repairs[-1] == f"{host.b}/diff"  # before the files leave that path


def test_an_undo_waits_for_the_stop_a_cut_off_park_left(host, monkeypatch):
    def killed(container):
        raise KeyboardInterrupt

    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(swap, "stop", killed)
        go(host, "park")
    pod = host.containers["aaaa"]
    assert pod["State"]["Running"] and pod["Name"] == "/pod__prev"

    def unconfirmed(container):
        raise swap.Refused("stop_unconfirmed", container, retry=True)

    with monkeypatch.context() as m, pytest.raises(swap.Refused, match="stop_unconfirmed"):
        m.setattr(swap, "stop", unconfirmed)
        swap.LayerSwap("pod-id").recover()
    assert host.journal.exists()  # the next recover asks again
    assert swap.LayerSwap("pod-id").recover() == {"pod": "aaaa"}
    assert not pod["State"]["Running"]  # so the caller's start is the last word
    assert_pod(host, "aaaa")


def test_an_undo_before_the_park_leaves_the_pod_running(host):
    go(host, "prepare").undo()
    assert host.containers["aaaa"]["State"]["Running"]
    assert_pod(host, "aaaa")


@pytest.mark.parametrize("name", ["pod__prev", "kept_2"])
def test_an_undo_before_the_park_never_stops_a_pod_running_under_another_name(host, monkeypatch, name):
    host.containers["aaaa"]["Name"] = f"/{name}"
    swap.LayerSwap("pod-id").prepare(["pod", "pod__prev"], "kept_", "token")
    monkeypatch.setattr(swap, "stop", lambda container: pytest.fail("the pod was stopped"))
    assert swap.LayerSwap("pod-id").recover() == {"pod": "aaaa"}
    assert host.containers["aaaa"]["State"]["Running"]
    assert_pod(host, "aaaa")


def test_a_start_that_docker_has_not_ended_is_not_undone(host):
    job = go(host, "exchange")
    host.start_error = TimeoutError()
    with pytest.raises(swap.Refused, match="still_starting"):
        job.start()
    assert host.journal.exists() and (host.b / "diff/file").exists()


def test_committed_is_finished_and_not_undone(host, monkeypatch):
    job = go(host, "start")
    monkeypatch.setattr(job, "_finish", lambda: 1 / 0)
    assert "ZeroDivisionError" in job.commit()["left"]  # the recreate is still a success
    assert swap.LayerSwap("pod-id").recover() == {"pod": "bbbb"}
    assert_pod(host, "bbbb")


@pytest.mark.parametrize("until", ("prepare", "park", "create"))
def test_a_commit_before_the_exchange_is_refused_and_keeps_the_files(host, until):
    job = go(host, until)
    with pytest.raises(swap.Refused, match="not_exchanged"):
        job.commit()
    assert job.undo() == {"pod": "aaaa"}
    assert_pod(host, "aaaa")


@pytest.mark.parametrize("end", ("commit", "undo", "delete"))
def test_a_commit_after_the_end_writes_no_journal(host, end):
    job = go(host, "start")
    getattr(job, end)()
    left = set(host.containers)
    with pytest.raises(swap.Refused, match="nothing_to_commit"):
        job.commit()
    assert set(host.containers) == left and not host.journal.exists()


@pytest.mark.parametrize("until", STEPS)
def test_a_delete_removes_both_and_undoes_nothing(host, until):
    go(host, until)
    repairs = len(host.repairs)
    swap.LayerSwap("pod-id").delete()
    assert not host.containers and not host.journal.exists() and len(host.repairs) == repairs
    assert not host.a.exists() and not host.b.exists()


def test_a_replacement_docker_forgot_in_a_power_cut_leaves_nothing_behind(host):
    go(host, "exchange")
    del host.containers["bbbb"]
    swap.LayerSwap("pod-id").recover()
    assert_pod(host, "aaaa")
    assert not host.b.exists() and not os.path.lexists(host.b.parent / "l/LINKbbbb")


@pytest.mark.parametrize("until", ("create", "exchange", "start"))
def test_an_old_container_docker_no_longer_knows_leaves_the_pod_to_the_replacement(host, until):
    go(host, until)
    if until == "start":
        shutil.rmtree(host.a)  # docker rm; in the other cases a power cut lost Docker's record of it
    del host.containers["aaaa"]
    assert swap.LayerSwap("pod-id").recover() == {"pod": "bbbb"}
    assert not host.containers["bbbb"]["State"]["Running"] and not host.a.exists()
    assert_pod(host, "bbbb")


def test_a_committed_replacement_docker_no_longer_knows_gives_the_pod_back(host, monkeypatch):
    job = go(host, "start")
    monkeypatch.setattr(job, "_finish", lambda: 1 / 0)
    job.commit()
    del host.containers["bbbb"]
    assert swap.LayerSwap("pod-id").recover() == {"pod": "aaaa"}
    assert_pod(host, "aaaa")
    assert not host.b.exists()


@pytest.mark.parametrize("committed", (False, True))
def test_files_removed_with_their_container_leave_no_empty_pod(host, monkeypatch, committed):
    job = go(host, "start")
    if committed:
        monkeypatch.setattr(job, "_finish", lambda: 1 / 0)
        job.commit()
    swap.docker("DELETE", "/containers/bbbb")
    assert swap.LayerSwap("pod-id").recover() == {"pod": None}  # the caller starts the pod fresh
    assert not host.containers and not host.a.exists() and not host.journal.exists()


def test_files_that_no_container_has_stay_on_the_disk(host):
    go(host, "exchange")
    host.containers.clear()
    with pytest.raises(swap.Refused, match="no_container_for_files"):
        swap.LayerSwap("pod-id").recover()
    assert host.journal.exists() and (host.b / "diff/file").exists()


@pytest.mark.parametrize("until", ("park", "exchange"))
def test_an_undo_whose_owner_repair_is_refused_keeps_the_journal(host, monkeypatch, until):
    go(host, until)
    on_host = swap.on_host

    def refuses(command, *args, **kw):
        if command == "python3":
            return SimpleNamespace(returncode=1, stdout="owners from several slices", stderr="")
        return on_host(command, *args, **kw)

    with monkeypatch.context() as m, pytest.raises(swap.Refused, match="owners_not_repaired"):
        m.setattr(swap, "on_host", refuses)
        swap.LayerSwap("pod-id").recover()
    assert host.journal.exists() and "aaaa" in host.containers
    assert swap.LayerSwap("pod-id").recover() == {"pod": "aaaa"}
    assert_pod(host, "aaaa")


def test_the_lock_is_the_hosts_and_the_same_as_a_starts(host, monkeypatch, tmp_path, capsys):
    path = shlex.split(docker_service._pod_start_fence_lock("pod-id"))[0]
    assert path == f"{swap.LOCKS}pod-id" == "/proc/1/root/run/lock/lium-pod-start.pod-id"
    monkeypatch.setattr(swap, "LOCKS", f"{tmp_path}/lock.")
    monkeypatch.setattr(swap, "lock", None)
    monkeypatch.setattr(swap.sys, "stdin", [])
    go(host, "exchange")
    with open(f"{tmp_path}/lock.pod-id", "a") as other:  # a start, or the helper of another executor container
        fcntl.flock(other, fcntl.LOCK_SH)
        swap.main("pod-id", "0", "recover", "")
        assert json.loads(capsys.readouterr().out)["reason"] == "locked"
        assert (host.b / "diff/file").exists() and host.journal.exists()
    swap.main("pod-id", "0", "recover", "")
    assert json.loads(capsys.readouterr().out) == {"ok": True, "pod": "aaaa"}
    assert_pod(host, "aaaa")


def test_files_at_neither_path_change_nothing(host):
    go(host, "create")
    host.a.rename(host.a.with_name("gone"))
    with pytest.raises(RuntimeError, match="neither path"):
        swap.LayerSwap("pod-id").recover()
    assert set(host.containers) == {"aaaa", "bbbb"} and host.journal.exists()


def test_a_layer_is_free_after_three_reads_with_nothing_open_in_it(host):
    inside = [f"{host.a}/diff/some/dir"]
    host.sysbox = [[], inside, [], [], inside, [], [], [], inside]
    go(host, "park")
    assert host.sysbox == [inside]


def test_refused_while_the_pod_is_untouched(host, monkeypatch):
    def reason():
        before = json.dumps(host.containers)
        with pytest.raises(swap.Refused) as refused:
            go(host, "prepare")
        assert json.dumps(host.containers) == before and not host.journal.exists()
        return refused.value.reason, refused.value.retry

    host.images.clear()
    assert reason() == ("image_gone", False)
    host.images.add("sha256:image")
    monkeypatch.setattr(swap.os, "statvfs", lambda path: SimpleNamespace(f_bavail=0, f_frsize=4096))
    assert reason() == ("no_space", False)
    host.containers["aaaa"]["GraphDriver"]["Name"] = "btrfs"
    assert reason() == ("storage_driver", False)
    monkeypatch.setattr(swap.os, "uname", lambda: SimpleNamespace(release="5.15.0-164-generic"))
    assert reason() == ("kernel_too_old", False)


@pytest.mark.parametrize("running", [True, False])
@pytest.mark.parametrize("length, refused", [(4095, False), (4096, True)])
def test_a_path_sysbox_fails_at_is_refused(host, monkeypatch, length, refused, running):
    host.containers["aaaa"]["State"]["Running"] = running
    files = f"{host.a}/diff"
    folder, left = os.open(files, os.O_PATH), length - len(files)
    while left:
        name = "d" * min(left - 1, 200 if left != 202 else 199)
        os.mkdir(name, dir_fd=folder)
        inner = os.open(name, os.O_PATH, dir_fd=folder)
        os.close(folder)
        folder, left = inner, left - len(name) - 1
    os.close(folder)
    on_host = swap.on_host
    monkeypatch.setattr(swap, "on_host", lambda *command, **kw: (
        subprocess.run(command, capture_output=True, text=True) if command[0] == "env" else on_host(*command)))
    if refused:
        with pytest.raises(swap.Refused, match="path_too_long") as error:
            go(host, "prepare")
        assert not error.value.retry and not host.journal.exists()
    else:
        go(host, "prepare")
    assert host.containers["aaaa"]["State"]["Running"] == running


def test_prepare_tells_the_disk_limit_the_pod_keeps(host):
    assert swap.LayerSwap("pod-id").prepare(["pod"], "kept_", "token") == {
        "container": "aaaa", "image": "sha256:image", "disk_limit": "1g"}


def test_the_container_an_earlier_failed_try_left_is_the_pod(host):
    host.containers["aaaa"]["Name"] = "/kept_2"
    assert go(host, "prepare").journal["a"]["id"] == "aaaa"
    host.journal.unlink()
    host.containers.clear()
    assert swap.LayerSwap("pod-id").prepare(["pod"], "kept_", "token") == {"container": None}
    assert not host.journal.exists()  # nothing to keep: the caller starts the pod fresh
