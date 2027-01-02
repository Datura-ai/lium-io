#!/usr/bin/python3
"""Proves pod_layer_swap.py on a real machine before a validator uses it (DAH-8672). Not part of the test suite.

Root on a throwaway machine with Docker, Sysbox and the boot repair of nvidia_docker_sysbox_setup.sh; run it once per
storage setup: overlay2 on XFS with pquota, overlay2 without quotas, the containerd image store. The program runs in a
container like the executor's.

    pod_layer_swap_gate.py run [case ...]        every case, stops at the first failure
    pod_layer_swap_gate.py arm                   brings one pod to each crash point, then cuts the power (sysrq b)
    pod_layer_swap_gate.py check                 after that boot: every pod is recovered with its files

GATE_GPUS=0,1:1,2,3 gives the pods GPUs before:after a recreate. Exit 0: every assert held.
"""
import fcntl
import importlib.util
import json
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROGRAM = next(p for p in (HERE / "pod_layer_swap.py", HERE / "../../neurons/validators/src/miner_jobs/pod_layer_swap.py")
               if p.exists())
SETUP = next(p for p in (HERE / "nvidia_docker_sysbox_setup.sh", HERE / "../../neurons/executor/nvidia_docker_sysbox_setup.sh")
             if p.exists())
REPAIR = re.search(r"^layer_reset_program\(\) \{\n.*?<<'PY'\n(.*?\n)PY\n", SETUP.read_text(), re.S | re.M)[1]
spec = importlib.util.spec_from_file_location("pod_layer_swap", PROGRAM)
swap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(swap)
swap.repair_program = REPAIR

IMAGE, FLAT, VOLUMES = "gate-image", "gate-flat", "gate-volumes"
EXECUTOR, OTHER_EXECUTOR = "gate_executor", "gate_other_executor"
STATE = Path("/root/pod_layer_swap_gate.json")
BOOT = "/proc/sys/kernel/random/boot_id"
SIZE_MB = 512
STEPS = ("prepare", "park", "create", "exchange", "start")
GPUS = (os.environ.get("GATE_GPUS") or ":").split(":")
# what the validator asks for a storage-limited Sysbox pod, with Docker's own driver in place of the loopback plugin
INNER_DOCKER = [{"Type": "volume", "Target": "/var/lib/docker", "VolumeOptions": {"DriverConfig": {"Name": "local"}}}]

DOCKERFILE = """FROM debian:bookworm-slim
RUN apt-get -qq update && apt-get -qq install -y gocryptfs fuse3 libcap2-bin acl attr >/dev/null
RUN mkdir /usr/share/gate && echo image > /usr/share/gate/deleted && echo image > /usr/share/gate/changed
"""
# everything a layer can hold that a plain copy loses
FILL = r"""set -e
mkdir -p /renter/many; cd /renter
for d in $(seq 1 20); do mkdir many/$d; for f in $(seq 1 50); do echo $d-$f > many/$d/$f; done; done
head -c 20000000 /dev/urandom > big; ln big hard; ln -s big soft; mkfifo pipe
echo 'echo suid' > suid; chown 1000:1000 many/1 suid; chmod 4755 suid
cp /bin/cat capable; setcap cap_net_raw+ep capable
echo acl > acl; setfacl -m u:1234:r acl || true  # not on every kernel under Sysbox
mkdir -p /var/lib/docker/gate; echo nested > /var/lib/docker/gate/file; chown 1000:1000 /var/lib/docker/gate/file
rm /usr/share/gate/deleted; echo renter > /usr/share/gate/changed; mkdir /usr/share/gate/new
"""
MANIFEST = r"""set -e
cd /; find renter usr/share/gate var/lib/docker/gate -printf '%p %y %m %U %G %n %l\n' | sort
find renter usr/share/gate var/lib/docker/gate -type f -print0 | sort -z | xargs -0 sha256sum
getcap renter/capable; getfacl -n renter/acl
stat -c '%n %u %g %a' / /usr/bin/passwd /etc/shadow
"""


def sh(*args, ok=True, **kw):
    r = subprocess.run(args, capture_output=True, text=True, **kw)
    assert not ok or r.returncode == 0, f"{' '.join(args)[:200]}: {r.stderr.strip()[-600:]}"
    return r.stdout.strip() if ok else r


def docker(*args, **kw):
    return sh("docker", *args, **kw)


def has_quota():
    info = json.loads(docker("info", "-f", "{{json .}}"))
    return info["Driver"] == "overlay2" and "prjquota" in sh("findmnt", "-no", "OPTIONS", "-T", info["DockerRootDir"])


class Session:
    """What the validator does over SSH into the executor's container: one process, one JSON line each way."""

    def __init__(self, pod, wait=5, first="recover", executor=EXECUTOR):
        self.process = subprocess.Popen(
            ["docker", "exec", "-i", executor, "python3", "-I", str(PROGRAM), pod.id, str(wait), first, REPAIR],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.first = self.answer()

    def send(self, do, **args):
        self.process.stdin.write(json.dumps({"do": do, **args}).encode() + b"\n")
        self.process.stdin.flush()

    def answer(self):
        return json.loads(self.process.stdout.readline())

    def silent_for(self, seconds):
        return not select.select([self.process.stdout], [], [], seconds)[0]

    def try_(self, do, **args):
        self.send(do, **args)
        return self.answer()

    def ask(self, do, **args):
        reply = self.try_(do, **args)
        assert reply["ok"], f"{do}: {reply}"
        return reply

    def close(self):
        self.process.stdin.close()
        assert self.process.wait(30) == 0


class Pod:
    noted = False

    def __init__(self, runtime="sysbox-runc", image=IMAGE, quota=None, **host):
        self.id = str(uuid.uuid4())
        self.name = f"gate_{self.id[:8]}"
        self.image = image
        self.size = f"{SIZE_MB}m" if (has_quota() if quota is None else quota) else None
        self.host = {"Runtime": runtime, **({"StorageOpt": {"size": self.size}} if self.size else {}), **host}
        self.round, self.manifest = 0, None

    def config(self, **host):
        """The next container: Docker's own create body, as the validator sends it."""
        self.round += 1
        gpus = GPUS[0] if self.round == 1 else GPUS[-1]
        devices = [{"Driver": "nvidia", "DeviceIDs": gpus.split(","), "Capabilities": [["gpu"]]}] if gpus else None
        return {"Image": self.image, "Cmd": ["sleep", "infinity"], "Env": [f"ROUND={self.round}"],
                "Labels": {swap.TOKEN_LABEL: f"{self.id}-{self.round}"},
                "ExposedPorts": {port: {} for port in host.get("PortBindings", ())},  # Docker 26 needs both
                "HostConfig": {**self.host, "DeviceRequests": devices, **host}}

    def up(self):
        swap.docker("POST", "/containers/create", self.config(), name=self.name)
        docker("update", "--restart=unless-stopped", self.name)
        docker("start", self.name)
        self.sh(FILL)
        filled = self.sh(MANIFEST)
        # a recreate must cost no more than a stop and a start do: Sysbox changes every owner on both
        docker("restart", "-t", "2", self.name)
        self.manifest = self.sh(MANIFEST)
        assert " 4755 1000 1000 " in self.manifest, self.manifest[-3000:]
        lost = sorted(set(filled.splitlines()) - set(self.manifest.splitlines()))
        if lost and not Pod.noted:
            print("    a plain restart alone already loses:", *lost, sep="\n      ", flush=True)
            Pod.noted = True
        os.sync()
        return self

    def sh(self, script, ok=True):
        return docker("exec", self.name, "bash", "-c", script, ok=ok)

    def info(self):
        return json.loads(docker("inspect", self.name))[0]

    def check(self):
        """The renter's files, owners and deletions, the new container's env and GPUs, the disk limit, the restart policy."""
        found = self.sh(MANIFEST)
        assert found == self.manifest, "\n".join(sorted(set(found.splitlines()) ^ set(self.manifest.splitlines()))[:20])
        assert self.sh("test -e /usr/share/gate/deleted", ok=False).returncode == 1
        info = self.info()
        assert self.sh("echo $ROUND") == next(e for e in info["Config"]["Env"] if e.startswith("ROUND="))[6:]
        assert info["HostConfig"]["RestartPolicy"]["Name"] == "unless-stopped", info["HostConfig"]["RestartPolicy"]
        assert len(self.containers()) == 1, self.containers()
        assert not os.path.exists(f"{swap.JOURNALS}/{self.id}.json")
        if GPUS[0]:
            gpus = GPUS[0] if int(self.sh("echo $ROUND")) == 1 else GPUS[-1]
            assert len(self.sh("nvidia-smi -L").splitlines()) == len(gpus.split(","))
        if self.size:
            disk_limit(self)
            full = self.sh(f"head -c {(SIZE_MB + 50) << 20} /dev/zero > /filler", ok=False)
            assert full.returncode != 0 and "No space" in full.stderr, full
            self.sh("rm /filler")

    def containers(self):
        rows = docker("ps", "-a", "--no-trunc", "--format", f'{{{{.ID}}}} {{{{.Label "{swap.TOKEN_LABEL}"}}}}').splitlines()
        return [row.split()[0] for row in rows if f" {self.id}-" in row]

    def session(self, wait=5, first="recover"):
        s = Session(self, wait, first)
        assert s.first["ok"], s.first
        return s

    def arguments(self, **host):
        """What each step of a recreate is asked with."""
        config = self.config(**host)
        return {"prepare": {"names": [self.name], "kept_prefix": f"kept_{self.id}_", "token": config["Labels"][swap.TOKEN_LABEL]},
                "park": {"aside": f"{self.name}__prev"}, "create": {"version": "1.44", "config": config}}

    def go(self, s, until="start", **host):
        """The steps of a recreate up to and with `until`; returns how long each took."""
        self.old, arguments, took = self.info()["Id"], self.arguments(**host), {}
        for step in STEPS[:STEPS.index(until) + 1]:
            begun = time.monotonic()
            s.ask(step, **arguments.get(step, {}))
            took[step] = time.monotonic() - begun
        return took

    def recreate(self, **host):
        s = self.session()
        self.took = self.go(s, **host)
        assert "left" not in s.ask("commit")
        s.close()
        assert docker("ps", "-aq", "--filter", f"id={self.old}") == ""

    def undo(self, s):
        assert s.ask("undo")["pod"] == self.old
        s.close()
        docker("start", self.name)

    def delete(self):
        """Nothing of the pod stays on the disk, with a journal or without."""
        paths = [swap.layer_of(json.loads(docker("inspect", c))[0]) for c in self.containers()]
        self.session(first="delete").close()
        for container in self.containers():  # had no journal: a delete as today
            docker("rm", "-fv", container)
        deadline = time.monotonic() + 30  # containerd removes a snapshot's directory a moment later
        while any(os.path.exists(p["dir"]) for p in paths) and time.monotonic() < deadline:
            time.sleep(1)
        for p in paths:
            assert not os.path.exists(p["dir"]), p["dir"]
            assert "link" not in p or not os.path.lexists(f"{os.path.dirname(p['dir'])}/l/{p['link']}")
        assert not os.path.exists(f"{swap.JOURNALS}/{self.id}.json")


def store_is_clean():
    """No layer directory, overlay link or journal that no container owns: a swap that lost track of one leaves it."""
    root = docker("info", "-f", "{{.DockerRootDir}}")
    if docker("info", "-f", "{{.Driver}}") == "overlay2":
        dirs = {d for d in os.listdir(f"{root}/overlay2") if os.path.exists(f"{root}/overlay2/{d}/link")}
        links = {os.readlink(f"{root}/overlay2/l/{x}").split("/")[1]: x for x in os.listdir(f"{root}/overlay2/l")}
        assert set(links) == dirs, set(links) ^ dirs
        for d, link in links.items():
            assert swap.read(f"{root}/overlay2/{d}/link") == link, d
        owned = {Path(swap.read(str(m))).name for m in Path(root, "image/overlay2/layerdb/mounts").glob("*/mount-id")}
        images = {Path(swap.read(str(m))).name for m in Path(root, "image/overlay2/layerdb/sha256").glob("*/cache-id")}
        known = owned | {f"{o}-init" for o in owned} | images
        layers = {d for d in dirs if len(d) >= 64}  # shorter names are the image build's cache
        assert not layers - known, layers - known
    assert "layer_swap_new_" not in docker("ps", "-a", "--format", "{{.Names}}")
    assert not list(Path(swap.JOURNALS).glob("*")) if os.path.isdir(swap.JOURNALS) else True


# --- cases ---------------------------------------------------------------------------------------------------------

def whole_life(pod):
    """An undone recreate keeps the pod, a done one keeps the files, and a delete leaves nothing."""
    pod.up()
    s = pod.session()
    pod.go(s, "exchange")
    s.ask("exchange")  # a repeated request moves nothing back
    pod.undo(s)
    pod.check()
    pod.recreate()
    pod.check()
    docker("restart", "-t", "2", pod.name)
    pod.check()
    pod.delete()


def case_sysbox():
    whole_life(Pod())


def case_runc():
    whole_life(Pod(runtime="runc"))


def case_flattened_image():
    if not docker("images", "-q", FLAT):
        docker("rm", "-f", "gate_flat", ok=False)
        docker("create", "--name", "gate_flat", IMAGE)
        sh("bash", "-c", f"docker export gate_flat | docker import - {FLAT}")
        docker("rm", "gate_flat")
    whole_life(Pod(image=FLAT))


def case_image_volumes():
    """An image that declares VOLUME /var/lib/docker, like Docker-in-Docker ones: the renter's Docker data stays through an
    undo, recreates and a restart, a detached Volume does not come back, and nothing is left once the pod is gone."""
    sh("docker", "build", "-q", "-t", VOLUMES, "-", input=f"FROM {IMAGE}\nVOLUME /var/lib/docker\n")
    before = set(docker("volume", "ls", "-q").split())
    for runtime, mounts in (("sysbox-runc", []), ("sysbox-runc", INNER_DOCKER), ("runc", [])):
        detached = f"gate_{uuid.uuid4().hex[:8]}"
        pod = Pod(runtime=runtime, image=VOLUMES, Binds=[f"{detached}:/mnt"], Mounts=mounts).up()
        [data] = [m["Name"] for m in pod.info()["Mounts"] if m["Destination"] == "/var/lib/docker"]
        s = pod.session()
        pod.go(s)
        pod.undo(s)
        pod.check()
        pod.host["Binds"] = []
        for _ in range(3):  # from the second on the volume is a named mount of the old container
            pod.recreate()
            pod.check()
            assert [(m["Name"], m["Destination"]) for m in pod.info()["Mounts"]] == [(data, "/var/lib/docker")]
        docker("restart", "-t", "2", pod.name)
        pod.check()
        pod.delete()
        assert set(docker("volume", "ls", "-q").split()) - before == {data, detached}
        assert data in docker("volume", "ls", "-q", "--filter", "dangling=true").split()  # the node check removes it
        docker("volume", "rm", data, detached)


def case_encrypted_volume():
    """The validator mounts the volume after each start; files the layer holds under the mount path stay hidden there."""
    volume = f"gate_{uuid.uuid4().hex[:8]}"
    fuse = {"PathOnHost": "/dev/fuse", "PathInContainer": "/dev/fuse", "CgroupPermissions": "rwm"}
    pod = Pod(Binds=[f"{volume}:/lium-cipher"], Devices=[fuse]).up()
    mount = "set -e; echo pw | gocryptfs -q -nonempty -allow_other /lium-cipher /workspace; "
    pod.sh("set -e; mkdir -p /workspace; echo hidden > /workspace/under; echo pw | gocryptfs -q -init /lium-cipher")
    if pod.sh("ls -l /dev/fuse; " + mount, ok=False).returncode:
        print("    no FUSE device after a plain restart", pod.sh("ls -l /dev/fuse; mount | grep fuse", ok=False), flush=True)
        pod.recreate()
        pod.sh(mount)
    pod.sh("echo secret > /workspace/file")
    for _ in range(2):
        pod.recreate()
        assert pod.sh("cat /workspace/under") == "hidden"
        assert pod.sh(mount + "test ! -e /workspace/under; cat /workspace/file") == "secret"
        pod.check()
    pod.delete()
    docker("volume", "rm", volume)


def case_full_quota():
    """Docker cannot start any container on a used-up limit, today either: refused, and the pod runs on."""
    if not has_quota():
        return "no disk quota in this setup"
    pod = Pod().up()
    pod.sh("head -c 4G /dev/zero > /full; cat /dev/zero >> /full", ok=False)
    s = pod.session()
    refused = s.try_("prepare", **pod.arguments()["prepare"])
    assert refused["reason"] == "no_space" and not refused["retry"], refused
    s.close()
    pod.round = 1
    pod.sh("rm /full")
    pod.check()
    pod.recreate()
    pod.check()
    pod.delete()


def disk_limit(pod):
    """The pod's own limit moved with its files."""
    kb = int(pod.sh("df -k --output=size / | tail -n 1"))
    assert kb == SIZE_MB * 1024, kb


def case_large():
    """100 GB (allocated, not written), a million files and 500,000 more in the inner Docker's volume: the exchange
    itself takes no longer. Sysbox changes the owner of every file at a stop, which can outlast docker stop."""
    pod = Pod(quota=False, Mounts=INNER_DOCKER).up()
    [data] = [m["Name"] for m in pod.info()["Mounts"]]
    pod.sh("fallocate -l 100G /large; mkdir /files; cd /files; seq 1000000 | xargs touch")
    s = pod.session()
    before = pod.go(s, "park")["park"]  # without the volume's files: the difference is what they cost a reboot
    pod.undo(s)
    pod.check()
    pod.sh("mkdir /var/lib/docker/files; cd /var/lib/docker/files; seq 500000 | xargs touch")
    pod.recreate()
    assert pod.sh("stat -c %s /large; ls -U /files | wc -l").split() == [str(100 << 30), "1000000"]
    assert pod.sh("ls -U /var/lib/docker/files | wc -l") == "500000"
    assert pod.took["exchange"] < 6, pod.took  # of it 2 s are the three reads that show the layers free
    pod.check()
    pod.delete()
    docker("volume", "rm", data)
    return ("ok, " + ", ".join(f"{step} {seconds:.2f} s" for step, seconds in pod.took.items())
            + f"; park without the volume's files {before:.2f} s")


def owners(pod):
    """How many entries of the pod's layer are owned from Sysbox's range."""
    first, count = subuid_range()
    layer = swap.layer_of(pod)["dir"][len(swap.HOST):]
    return int(sh("bash", "-c", f"find {layer}/{{diff,fs}} -uid +{first - 1} -uid -{first + count} 2>/dev/null | wc -l"))


def subuid_range():
    line = next(x for x in Path("/etc/subuid").read_text().splitlines() if x.startswith("sysbox:"))
    return tuple(map(int, line.split(":")[1:]))


def case_slow_stop():
    """Docker says exited while Sysbox still gives the files their owners back, as on a slow disk: here sysbox-mgr is
    halted in the middle of it. The park must wait, or the exchange would leave files with a wrong owner."""
    pod = Pod(quota=False).up()
    pod.sh("mkdir /files; cd /files; seq 200000 | xargs touch")
    manager = int(sh("pgrep", "-x", "sysbox-mgr"))
    s = pod.session()
    arguments = pod.arguments()
    pod.old = pod.info()["Id"]
    s.ask("prepare", **arguments["prepare"])
    path = swap.layer_of(pod.info())["dir"][len(swap.HOST):] + "/"
    s.send("park", **arguments["park"])
    try:
        while not any(p.startswith(path) for p in swap.open_in_sysbox()):
            assert s.silent_for(0), ("answered before Sysbox was seen in the layer", s.answer())
        os.kill(manager, signal.SIGSTOP)
        begun = time.monotonic()
        while swap.running(swap.inspect(pod.old)) and time.monotonic() - begun < 180:
            time.sleep(1)
        exited = not swap.running(swap.inspect(pod.old))
        assert s.silent_for(10), s.answer()
        left = owners(swap.inspect(pod.old))
        assert left, "Sysbox was done before it was halted"
    finally:
        os.kill(manager, signal.SIGCONT)
    assert s.answer()["ok"]
    assert owners(swap.inspect(pod.old)) == 0
    for step in ("create", "exchange", "start", "commit"):
        s.ask(step, **arguments.get(step, {}))
    s.close()
    pod.check()
    pod.delete()
    return f"ok, Docker said {'exited' if exited else 'running'} with {left} files not yet given back"


def case_shifted_owners():
    """What a stop that was cut off leaves: files in Sysbox's range below a top that is already owned by 0."""
    pod = Pod().up()
    docker("stop", "-t", "2", pod.name)
    time.sleep(5)
    first, _ = subuid_range()
    layer = swap.layer_of(pod.info())
    top = Path(layer["dir"], os.path.basename(layer["upper"]))
    for entry in [*top.glob("renter/**/*"), top / "renter"]:
        stat = entry.lstat()
        if stat.st_uid >= first:
            continue  # a hard link seen before
        capability = "security.capability"
        kept = capability in os.listxattr(entry, follow_symlinks=False) and os.getxattr(entry, capability)
        os.lchown(entry, stat.st_uid + first, stat.st_gid + first)  # the kernel drops setuid bits and capabilities
        if not entry.is_symlink():
            entry.chmod(stat.st_mode & 0o7777)
        if kept:
            os.setxattr(entry, capability, kept)
    assert owners(pod.info()) and top.stat().st_uid == 0
    pod.recreate()
    pod.check()
    pod.delete()


def case_long_path():
    """A path that is too long only on the host: a stop would end the pod for good, and no replacement starts on it."""
    pod = Pod().up()
    pod.sh("n=$(printf 'd%.0s' $(seq 200)); d=/long; for i in $(seq 20); do d=$d/$n; done; mkdir -p $d; echo long > $d/file")
    pod.old = pod.info()["Id"]

    def refused(runs):
        s = pod.session()
        reply = s.try_("prepare", **pod.arguments()["prepare"])
        assert (reply["reason"], reply["retry"]) == ("path_too_long", False), reply
        s.close()
        assert pod.info()["Id"] == pod.old and pod.info()["State"]["Running"] == runs

    refused(runs=True)
    pod.sh("rm -r /long")  # what the renter can do

    # the same path in the layer of a stopped pod
    docker("stop", "-t", "2", pod.name)
    time.sleep(5)
    layer = swap.layer_of(pod.info())
    top = Path(layer["dir"], os.path.basename(layer["upper"]))
    folder = os.open(top, os.O_PATH)
    for name in ("long", *["d" * 200] * 20):
        os.mkdir(name, dir_fd=folder)
        inner = os.open(name, os.O_PATH, dir_fd=folder)
        os.close(folder)
        folder = inner
    os.close(folder)
    refused(runs=False)
    shutil.rmtree(top / "long")
    pod.recreate()
    pod.check()
    pod.delete()
    return "refused, then recreated without it"


def case_connection_lost():
    """During the create and during the start: the pod's lock stays taken until Docker answers, and the next process
    gives the pod back. Then the same with the helper killed, where nothing holds the lock but Docker still works."""
    pod = Pod(quota=False).up()
    pod.sh("mkdir /files; cd /files; seq 200000 | xargs touch")
    for step in ("create", "start"):
        for killed in (False, True):
            s = pod.session()
            arguments = pod.arguments()
            pod.old = pod.info()["Id"]
            for before in STEPS[:STEPS.index(step)]:
                s.ask(before, **arguments.get(before, {}))
            s.send(step, **arguments.get(step, {}))
            time.sleep(0.3 if step == "start" else 0)
            if killed:
                sh("pkill", "-KILL", "-f", f"pod_layer_swap.py {pod.id}")
            s.process.stdin.close()
            if step == "start" and not killed:
                assert Session(pod, wait=0).first["reason"] == "locked"
            s = pod.session(wait=600)
            assert s.first["pod"] == pod.old, s.first
            s.close()
            docker("start", pod.name)
            pod.round -= 1
            pod.check()
    pod.delete()


def case_container_removed():
    """Somebody removes one of the two containers in the middle of a recreate."""
    pod = Pod().up()
    s = pod.session()
    pod.go(s)
    s.close()
    new = pod.info()["Id"]
    docker("rm", "-f", pod.old)
    s = pod.session()
    assert s.first["pod"] == new, s.first  # it has the files
    s.close()
    docker("start", pod.name)
    pod.check()

    s = pod.session()
    pod.go(s)
    s.close()
    docker("rm", "-f", pod.name)  # and the files with it: the empty old one must not become the pod
    s = pod.session()
    assert s.first["pod"] is None and not pod.containers(), s.first
    s.close()


def case_five_in_a_row():
    pod = Pod().up()
    for _ in range(5):
        pod.recreate()
        pod.check()
    other = Pod().up()  # Docker, not restarted since, still hands out good layers and limits
    other.check()
    pod.check()
    other.delete()
    pod.delete()


def case_start_fails():
    """The replacement cannot start: a taken port (Docker's own refusal), then one inside Sysbox after it changed owners."""
    port = subprocess.Popen([sys.executable, "-m", "http.server", "18099", "--bind", "127.0.0.1"], stderr=subprocess.DEVNULL)
    time.sleep(2)
    try:
        for bad in ({"PortBindings": {"80/tcp": [{"HostIp": "127.0.0.1", "HostPort": "18099"}]}},
                    {"Sysctls": {"net.ipv4.gate_none": "1"}}):
            pod = Pod().up()
            s = pod.session()
            pod.go(s, "exchange", **bad)
            refused = s.try_("start")
            assert refused["reason"] == "docker", refused
            pod.undo(s)
            pod.check()
            pod.recreate()
            pod.check()
            pod.delete()
    finally:
        port.kill()


def case_refusals():
    """Each leaves the pod as it was."""
    pod = Pod().up()

    # another process holds the pod's lock, also one in another executor container of the host
    s = pod.session()
    for executor in (EXECUTOR, OTHER_EXECUTOR):
        assert Session(pod, wait=1, executor=executor).first["reason"] == "locked"

    # the replacement would run under another runtime
    arguments = pod.arguments(Runtime="runc")
    pod.old = pod.info()["Id"]
    s.ask("prepare", **arguments["prepare"])
    s.ask("park", **arguments["park"])
    refused = s.try_("create", **arguments["create"])
    assert refused["reason"] == "other_runtime" and not refused["retry"], refused
    pod.undo(s)
    pod.check()

    # somebody started the empty replacement: nothing is exchanged under a running container
    s = pod.session()
    pod.go(s, "create")
    docker("start", f"layer_swap_new_{pod.id}")
    assert s.try_("exchange")["reason"] == "container_running"
    pod.undo(s)
    pod.check()

    # the boot's repair of every layer was cut off
    pending = Path(swap.OWNER_REPAIR_UNFINISHED)
    pending.parent.mkdir(exist_ok=True)
    pending.write_text("")
    s = pod.session()
    refused = s.try_("prepare", **pod.arguments()["prepare"])
    assert refused["reason"] == "owner_repair_unfinished" and refused["retry"], refused
    pending.unlink()
    s.close()
    pod.check()

    # an earlier failed try left the pod under the name it is kept with
    docker("stop", pod.name)
    kept = f"kept_{pod.id}_1"
    docker("rename", pod.name, kept)
    s = pod.session()
    arguments = pod.arguments()
    assert s.ask("prepare", **arguments["prepare"])["container"]
    for step in (*STEPS[1:], "commit"):
        s.ask(step, **arguments.get(step, {}))
    s.close()
    pod.check()
    pod.delete()
    assert pod.session().try_("prepare", **pod.arguments()["prepare"]) == {"ok": True, "container": None}


# --- crashes -------------------------------------------------------------------------------------------------------

POINTS = ["journal", "stopping", "parked", "repaired", "creating", "registered", "created", "linked", "exchanged", "starting",
          "started", "committed", "removed", "undo_exchanged", "deleting", "swapped_synced", "swapped"]


def bring_to(pod, point, die):
    """One recreate inside this process, cut off by die() at the point."""
    swap.lock = open(swap.LOCKS + pod.id, "a")
    fcntl.flock(swap.lock, fcntl.LOCK_EX)
    job = swap.LayerSwap(pod.id)
    arguments = pod.arguments()

    def after(function, when=lambda *args: True, sync=False):
        original = getattr(*function)

        def wrapped(*args, **kw):
            result = original(*args, **kw)
            if when(*args):
                if sync:
                    os.sync()
                die()
            return result
        setattr(*function, wrapped)

    def unanswered(method, path, body=None, timeout=0, **query):
        """The request reaches Docker, and then this process is gone."""
        connection = swap.DockerConnection("docker", timeout=60)
        connection.request(method, f"{path}?{swap.urllib.parse.urlencode(query)}", body and json.dumps(body),
                           {"Content-Type": "application/json"})
        time.sleep(0.05)
        die()

    def until(step):
        for s in STEPS[:STEPS.index(step) + 1]:
            getattr(job, s)(**arguments.get(s, {}))

    pod.old = pod.info()["Id"]
    whole_step = {"journal": "prepare", "created": "create", "exchanged": "exchange", "started": "start"}
    if point in whole_step:
        until(whole_step[point])
        die()
    if point == "stopping":  # Docker ends this stop ten seconds later, with nobody waiting for it
        until("prepare")
        swap.restart_policy(pod.old, {"Name": "no"})
        swap.rename(pod.old, arguments["park"]["aside"])
        unanswered("POST", f"/containers/{pod.old}/stop", t=10)
    if point == "parked":
        after((swap, "stop"))
    if point == "repaired":
        after((swap, "repair_owners"))
    if point == "creating":
        until("park")
        config = arguments["create"]["config"]
        config["HostConfig"]["StorageOpt"] = pod.host.get("StorageOpt")
        job.save(creating=True)
        unanswered("POST", "/containers/create", config, name=job.staging)
    if point == "registered":  # Docker has it, the journal does not
        after((swap, "docker"), lambda method, path, *_: path.endswith("/containers/create"))
    if point.startswith("swapped"):
        after((swap, "swap_directories"), sync=point.endswith("synced"))
    if point == "linked":
        original = swap.overwrite

        def first_only(path, text):
            changed = swap.read(path) != text
            original(path, text)
            if changed:
                die()
        swap.overwrite = first_only
    if point == "starting":
        until("exchange")
        unanswered("POST", f"/containers/{job.journal['b']['id']}/start")
    until("start")
    if point == "undo_exchanged":
        after((swap, "swap_directories"))
        job.undo()
    if point == "deleting":
        after((swap, "remove"))
        job.delete()
    if point == "committed":
        after((job, "save"))
    if point == "removed":
        after((swap, "remove"))
    job.commit()
    raise AssertionError(f"{point} was never reached")


def points():
    return [p for p in POINTS if p != "linked" or docker("info", "-f", "{{.Driver}}") == "overlay2"]


def recovered(pod, point, then_delete):
    if then_delete:
        pod.delete()
        return
    s = pod.session()  # recovery is the first thing the next process does
    s.close()
    if point == "deleting":
        assert s.first["pod"] is None and not pod.containers()
        return
    if point == "stopping":
        assert not pod.info()["State"]["Running"], "recovered while Docker was still stopping the pod"
    docker("start", pod.name)
    pod.round = int(pod.sh("echo $ROUND"))
    assert pod.round == (2 if point in ("committed", "removed") else 1)
    pod.check()
    pod.recreate()
    pod.check()
    pod.delete()


def case_validator_killed():
    for point in points():
        for then_delete in (False, True):
            pod = Pod().up()
            child = os.fork()
            if child == 0:
                try:
                    bring_to(pod, point, lambda: os.kill(os.getpid(), signal.SIGKILL))
                finally:
                    os._exit(1)
            assert os.WTERMSIG(os.waitpid(child, 0)[1]) == signal.SIGKILL, point
            recovered(pod, point, then_delete)
            print(f"    killed at {point}, then {'delete' if then_delete else 'recreate'}: ok", flush=True)


def arm():
    """Every point at once, each in its own process that stops there; then the power goes. The unsynced exchange is last:
    a later fsync of another pod would make it durable."""
    build()
    armed = []
    for point in points():
        for then_delete in (False, True):
            pod = Pod().up()
            armed.append((pod, point, then_delete))
    pods = [{**vars(p), "point": point, "then_delete": d} for p, point, d in armed]
    STATE.write_text(json.dumps({"boot": swap.read(BOOT), "pods": pods}))
    os.sync()
    for pod, point, _ in armed:
        child = os.fork()
        if child == 0:
            bring_to(pod, point, lambda: os.kill(os.getpid(), signal.SIGSTOP))
            os._exit(1)
        assert os.WIFSTOPPED(os.waitpid(child, os.WUNTRACED)[1]), point
        print(f"    armed {point}", flush=True)
    print("    power off", flush=True)
    Path("/proc/sysrq-trigger").write_text("b")


def check():
    state = json.loads(STATE.read_text())
    assert state["boot"] != swap.read(BOOT), "the power was never cut"
    for saved in state["pods"]:
        point, then_delete = saved.pop("point"), saved.pop("then_delete")
        pod = Pod.__new__(Pod)
        vars(pod).update(saved)
        recovered(pod, point, then_delete)
        print(f"    power cut at {point}, then {'delete' if then_delete else 'recreate'}: ok", flush=True)
    store_is_clean()
    STATE.unlink()


def build():
    if not docker("images", "-q", IMAGE):
        sh("docker", "build", "-q", "-t", IMAGE, "-", input=DOCKERFILE)
        for executor in (EXECUTOR, OTHER_EXECUTOR):
            docker("run", "-d", "--name", executor, "--restart=always", "--privileged", "--pid=host",
                   "-v", "/var/run/docker.sock:/var/run/docker.sock", "-v", f"{PROGRAM.parent}:{PROGRAM.parent}:ro",
                   "python:3.11-slim", "sleep", "infinity")


def run(names):
    build()
    cases = {k[5:]: v for k, v in globals().items() if k.startswith("case_")}
    for name in names or cases:
        begun = time.monotonic()
        note = cases[name]()
        store_is_clean()
        print(f"  {name}: {note or 'ok'} ({time.monotonic() - begun:.0f} s)", flush=True)


if __name__ == "__main__":
    print(docker("version", "-f", "Docker {{.Server.Version}}"), docker("info", "-f", "{{.Driver}}, quota:"), has_quota(),
          os.uname().release, flush=True)
    {"run": lambda: run(sys.argv[2:]), "arm": arm, "check": check}[sys.argv[1]]()
    print("PASSED", flush=True)
