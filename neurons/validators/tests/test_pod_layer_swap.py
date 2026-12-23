"""miner_jobs/pod_layer_swap.py on plain directories with a fake Docker; the pod-layer-swap workflow proves it on real ones."""
import json
from types import SimpleNamespace

import pytest
from miner_jobs import pod_layer_swap as swap


@pytest.fixture
def host(tmp_path, monkeypatch):
    """Two overlay2 layers, A with a renter's file, and a Docker that knows both containers."""
    overlay = tmp_path / "overlay2"
    containers = {}

    def add(cid, name, **labels):
        layer = overlay / cid
        (layer / "diff").mkdir(parents=True)
        (layer / "link").write_text(f"LINK{cid}")
        (layer / "lower").write_text(f"l/INIT{cid}:l/IMAGE")
        containers[cid] = {
            "Id": cid, "Name": f"/{name}", "Image": "sha256:image", "Config": {"Labels": labels},
            "State": {"Running": False, "Pid": 0}, "GraphDriver": {"Name": "overlay2", "Data": {"UpperDir": f"{layer}/diff"}},
            "HostConfig": {"Runtime": "runc", "RestartPolicy": {"Name": "unless-stopped"}}, "Mounts": [],
        }
        return layer

    def docker(command, *args, **_):
        if command == "container":
            if args[1] not in containers:
                raise swap.DockerError("No such container")
            return json.dumps([containers[args[1]]])
        if command == "rm":
            containers.pop(args[1], None)
        if command == "rename":
            if f"/{args[1]}" in [c["Name"] for c in containers.values()]:
                raise swap.DockerError("name is already in use")
            containers[args[0]]["Name"] = f"/{args[1]}"
        if command == "update":
            containers[args[1]]["HostConfig"]["RestartPolicy"] = {"Name": args[0].partition("=")[2]}
        if command == "ps":
            token = args[-1].rpartition("=")[2]
            return "\n".join(c for c, i in containers.items() if i["Config"]["Labels"].get(swap.TOKEN_LABEL) == token)
        return ""

    monkeypatch.setattr(swap, "docker", docker)
    monkeypatch.setattr(swap, "JOURNALS", str(tmp_path / "journals"))
    monkeypatch.setattr(swap, "VALIDATOR_STARTS", str(tmp_path))
    monkeypatch.setattr(swap, "overlay_feature", lambda options: None)
    monkeypatch.setattr(swap, "sysbox_log", lambda container: [])
    a = add("aaaa", "pod")
    (a / "diff/file").write_text("the renter's")
    job = swap.LayerSwap("pod-id")
    job.begin("pod", "aaaa", "token")
    containers["aaaa"]["Name"] = "/pod__kept"
    return SimpleNamespace(a=a, add=add, containers=containers, job=job, journal=tmp_path / "journals/pod-id.json")


def test_the_replacement_gets_the_files_the_name_and_the_restart_policy(host):
    assert host.containers["aaaa"]["HostConfig"]["RestartPolicy"]["Name"] == "no"
    b = host.add("bbbb", "pod", **{swap.TOKEN_LABEL: "token"})
    host.job.replace("bbbb")
    host.job.move()
    host.job.move()  # a repeated request must not swap them back
    assert (b / "diff/file").read_text() == "the renter's" and not (host.a / "diff/file").exists()
    assert [(d / "link").read_text() for d in (host.a, b)] == ["LINKaaaa", "LINKbbbb"]
    assert (b / "lower").read_text() == "l/INITbbbb:l/IMAGE"
    assert host.job.settle() == {"pod": "bbbb", "kept_by": "b"}
    assert list(host.containers) == ["bbbb"] and not host.journal.exists()
    assert host.containers["bbbb"]["HostConfig"]["RestartPolicy"]["Name"] == "unless-stopped"


def test_a_failed_start_gives_the_files_back(host):
    b = host.add("bbbb", "pod", **{swap.TOKEN_LABEL: "token"})
    host.job.replace("bbbb")
    host.job.move()
    host.job.move_back()
    assert (host.a / "diff/file").exists() and (b / "link").read_text() == "LINKbbbb"
    assert host.job.settle() == {"pod": "aaaa", "kept_by": "a"}
    assert host.containers["aaaa"]["Name"] == "/pod" and list(host.containers) == ["aaaa"]


def test_a_crash_before_the_replacement_was_written_down_keeps_the_pod(host):
    host.add("bbbb", "pod", **{swap.TOKEN_LABEL: "token"})
    assert swap.LayerSwap("pod-id").settle() == {"pod": "aaaa", "kept_by": "a"}
    assert host.containers["aaaa"]["Name"] == "/pod" and list(host.containers) == ["aaaa"]


def test_a_crash_right_after_the_exchange_is_finished_for_the_replacement(host):
    b = host.add("bbbb", "pod", **{swap.TOKEN_LABEL: "token"})
    host.job.replace("bbbb")
    swap.exchange(str(host.a), str(b))
    assert swap.LayerSwap("pod-id").settle() == {"pod": "bbbb", "kept_by": "b"}
    assert (b / "diff/file").exists() and (b / "link").read_text() == "LINKbbbb"


def test_a_running_replacement_or_another_image_is_refused(host):
    b = host.add("bbbb", "pod", **{swap.TOKEN_LABEL: "token"})
    host.job.replace("bbbb")
    host.containers["bbbb"]["State"] = {"Running": True, "Pid": 7}
    with pytest.raises(swap.Refused, match="container_running"):
        host.job.move()
    assert (host.a / "diff/file").exists()
    (b / "lower").write_text("l/INITbbbb:l/OTHER")
    host.containers["bbbb"]["State"] = {"Running": False}
    with pytest.raises(swap.Refused, match="other_image_layers"):
        host.job.replace("bbbb")


def test_a_volume_that_would_go_with_the_old_container_is_refused(host):
    host.add("bbbb", "pod", **{swap.TOKEN_LABEL: "token"})
    host.containers["aaaa"]["Mounts"] = [{"Type": "volume", "Name": "f" * 64, "Destination": "/var/lib/docker"},
                                         {"Type": "volume", "Name": "volume_1", "Destination": "/root"}, {"Type": "bind"}]
    with pytest.raises(swap.Refused, match="volume_not_carried_over: /var/lib/docker$"):
        host.job.replace("bbbb")
    host.containers["bbbb"]["Mounts"] = [{"Type": "volume", "Name": "f" * 64, "Destination": "/var/lib/docker"}]
    host.job.replace("bbbb")


def test_files_at_neither_path_change_nothing(host):
    host.add("bbbb", "pod", **{swap.TOKEN_LABEL: "token"})
    host.job.replace("bbbb")
    host.a.rename(host.a.with_name("gone"))
    with pytest.raises(RuntimeError, match="neither path"):
        swap.LayerSwap("pod-id").settle()
    assert set(host.containers) == {"aaaa", "bbbb"} and host.journal.exists()


def test_a_stop_sysbox_has_not_finished_is_waited_for_and_unsaved_nested_docker_data_is_refused(host, monkeypatch):
    host.add("bbbb", "pod", **{swap.TOKEN_LABEL: "token"})
    for container in host.containers.values():
        container["HostConfig"]["Runtime"] = "sysbox-runc"
    monkeypatch.setattr(swap, "repairs_owners", lambda info: True)
    monkeypatch.setattr(swap.time, "sleep", lambda seconds: None)
    stopping, done = ["unregister aaaa: chown"], ["unregistered container aaaa", "unregister aaaa: chown"]
    log = [stopping, stopping, done, done]
    monkeypatch.setattr(swap, "sysbox_log", lambda c: log.pop(0) if c == "aaaa" else [])
    host.job.replace("bbbb")
    assert log == []
    log += [done[:1] + ["sync-out for container aaaa failed: no space left"] + done[1:]] * 2
    with pytest.raises(swap.Refused, match="nested_docker_not_saved"):
        host.job.replace("bbbb")
    log += [[], []]
    with pytest.raises(swap.Refused, match="stop_unconfirmed"):
        host.job.replace("bbbb")


def test_only_what_sysbox_said_since_the_last_start_counts(monkeypatch):
    lines = ["unregistered container aaaa", "registered container aaaa", "sync-out for container aaaa failed"]
    monkeypatch.setattr(swap.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="\n".join(lines)))
    assert swap.sysbox_log("aaaa") == lines[:2]
