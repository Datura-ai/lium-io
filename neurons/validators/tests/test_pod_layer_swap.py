"""miner_jobs/pod_layer_swap.py on plain directories with a fake Docker; the pod-layer-swap workflow proves it on real ones."""
import json
import re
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
            "HostConfig": {"Runtime": "runc", "RestartPolicy": {"Name": "unless-stopped"}},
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
    monkeypatch.setattr(swap, "sysbox_log", lambda container: "")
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


def test_files_at_neither_path_change_nothing(host):
    host.add("bbbb", "pod", **{swap.TOKEN_LABEL: "token"})
    host.job.replace("bbbb")
    host.a.rename(host.a.with_name("gone"))
    with pytest.raises(RuntimeError, match="neither path"):
        swap.LayerSwap("pod-id").settle()
    assert set(host.containers) == {"aaaa", "bbbb"} and host.journal.exists()


def test_a_stop_that_sysbox_has_not_finished_is_waited_for(host, monkeypatch):
    host.add("bbbb", "pod", **{swap.TOKEN_LABEL: "token"})
    for container in host.containers.values():
        container["HostConfig"]["Runtime"] = "sysbox-runc"
    monkeypatch.setattr(swap, "repairs_owners", lambda info: True)
    monkeypatch.setattr(swap.time, "sleep", lambda seconds: None)
    log = ["unregister aaaa: chown", "unregister aaaa: chown", "unregistered container aaaa", "unregistered container aaaa"]
    monkeypatch.setattr(swap, "sysbox_log", lambda c: log.pop(0) if c == "aaaa" and log else "")
    host.job.replace("bbbb")
    assert log == []
    host.job.replace("bbbb")  # not running when the recreate began: Sysbox need not know it
    host.job.journal["ran"] = True
    with pytest.raises(swap.Refused, match="stop_unconfirmed"):
        host.job.replace("bbbb")


def test_the_line_after_a_finished_stop_does_not_hide_it(monkeypatch):
    lines = ["registered new container aaaa", "unregister aaaa: chown rootfs overlayfs upper layer at /data/docker/x",
             "unregistered container aaaa", "released resources for container aaaa"]

    def run(command, **kwargs):
        if command[0] == "systemctl":
            return SimpleNamespace(stdout="unit\n")
        pattern = next(a for a in command if a.startswith("--grep=")).partition("=")[2]
        return SimpleNamespace(stdout=next(line for line in reversed(lines) if re.search(pattern, line)))

    monkeypatch.setattr(swap.subprocess, "run", run)
    assert swap.wait_for_sysbox("aaaa") == "unregistered container aaaa"
    del lines[2:]
    assert swap.sysbox_log("aaaa") == "registered new container aaaa"
