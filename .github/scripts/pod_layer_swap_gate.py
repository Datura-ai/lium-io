#!/usr/bin/python3
"""Proves pod_layer_swap.py on a real machine before a validator uses it (DAH-8672). Not part of the test suite.

Root on a throwaway machine with Docker, Sysbox and lium-sysbox-runc (nvidia_docker_sysbox_setup.sh); run it once per
storage setup: overlay2 on XFS with pquota, overlay2 without quotas, the containerd image store.

    pod_layer_swap_gate.py run [case ...]        every case, stops at the first failure
    pod_layer_swap_gate.py arm                   brings one pod to each crash point, then cuts the power (sysrq b)
    pod_layer_swap_gate.py check                 after that boot: every pod is recovered with its files

GATE_GPUS=0,1:1,2,3 gives the pods GPUs before:after a recreate. Exit 0: every assert held.
"""
import fcntl
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROGRAM = next(p for p in (HERE / "pod_layer_swap.py", HERE / "../../neurons/validators/src/miner_jobs/pod_layer_swap.py")
               if p.exists())
spec = importlib.util.spec_from_file_location("pod_layer_swap", PROGRAM)
swap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(swap)

IMAGE, FLAT = "gate-image", "gate-flat"
STATE = Path("/root/pod_layer_swap_gate.json")
BOOT = "/proc/sys/kernel/random/boot_id"
SIZE_MB = 512
GPUS = (os.environ.get("GATE_GPUS") or ":").split(":")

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
    """What the validator does over SSH: one process, one JSON line each way."""

    def __init__(self, pod, wait=5):
        self.process = subprocess.Popen([sys.executable, "-I", str(PROGRAM), pod.id, str(wait)], text=True,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.first = json.loads(self.process.stdout.readline())

    def try_(self, do, **args):
        self.process.stdin.write(json.dumps({"do": do, **args}) + "\n")
        self.process.stdin.flush()
        return json.loads(self.process.stdout.readline())

    def ask(self, do, **args):
        reply = self.try_(do, **args)
        assert reply["ok"], f"{do}: {reply}"
        return reply

    def close(self):
        self.process.stdin.close()
        assert self.process.wait(30) == 0


class Pod:
    noted = False

    def __init__(self, runtime="sysbox-runc", image=IMAGE, args=(), quota=None):
        self.id = str(uuid.uuid4())
        self.name = f"gate_{self.id[:8]}"
        self.runtime, self.image, self.args = runtime, image, list(args)
        self.size = f"{SIZE_MB}m" if (has_quota() if quota is None else quota) else None
        self.round, self.manifest = 0, None

    def create(self, image=None, extra=(), background=False):
        self.round += 1
        self.token = f"{self.id}-{self.round}"
        gpus = GPUS[0] if self.round == 1 else GPUS[-1]
        command = ["docker", "create", "--name", self.name, "--label", f"{swap.TOKEN_LABEL}={self.token}",
                   "--runtime", self.runtime, "-e", f"ROUND={self.round}",
                   *(["--storage-opt", f"size={self.size}"] if self.size else []),
                   *(["--gpus", f'"device={gpus}"'] if gpus else []), *self.args, *extra, image or self.image,
                   "sleep", "infinity"]
        if background:
            return subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return sh(*command)

    def up(self):
        self.create()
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
        return docker("ps", "-aq", "--no-trunc", "--filter", f"name={self.name}").split()

    def session(self):
        s = Session(self)
        assert s.first["ok"], s.first
        return s

    def park(self, s):
        """begin, then what the validator does with the old container today"""
        self.old = self.info()["Id"]
        self.next_token = f"{self.id}-{self.round + 1}"
        got = s.ask("begin", name=self.name, container=self.old, token=self.next_token)
        docker("rename", self.name, f"{self.name}__kept_{int(time.time())}")
        docker("stop", "-t", "2", self.old)
        return got["image"]

    def recreate(self, extra=()):
        s = self.session()
        times = [time.monotonic()]
        image = self.park(s)
        times.append(time.monotonic())
        new = self.create(image, extra)
        s.ask("replace", container=new)
        times.append(time.monotonic())
        s.ask("move")
        times.append(time.monotonic())
        docker("start", new)
        times.append(time.monotonic())
        self.took = dict(zip(("stop", "create", "move", "start"), (b - a for a, b in zip(times, times[1:]))))
        s.ask("started")
        assert s.ask("settle")["pod"] == new
        s.close()
        assert docker("ps", "-aq", "--filter", f"id={self.old}") == ""

    def undo(self, s):
        s.ask("move_back")
        docker("start", self.old)
        s.ask("started")
        assert s.ask("settle")["pod"] == self.old
        s.close()

    def delete(self):
        """A pod's delete: finish what is journaled, then remove the pod; nothing of it stays on the disk."""
        s = self.session()
        s.close()
        paths = [swap.layer_of(json.loads(docker("inspect", c))[0]) for c in self.containers()]
        for container in self.containers():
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
    assert not list(Path(swap.JOURNALS).glob("*")) if os.path.isdir(swap.JOURNALS) else True


# --- cases ---------------------------------------------------------------------------------------------------------

def whole_life(pod):
    """An undone recreate keeps the pod, a done one keeps the files, and a delete leaves nothing."""
    pod.up()
    s = pod.session()
    s.ask("replace", container=pod.create(pod.park(s)))
    s.ask("move")
    s.ask("move")  # a repeated request moves nothing back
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


def case_encrypted_volume():
    """The validator mounts the volume after each start; files the layer holds under the mount path stay hidden there."""
    volume = f"gate_{uuid.uuid4().hex[:8]}"
    pod = Pod(args=["-v", f"{volume}:/lium-cipher", "--device", "/dev/fuse"]).up()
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


def case_anonymous_volumes():
    """The volume of a pod's inner Docker data has no name and goes with its container, unless the next one mounts it."""
    pod = Pod(args=["-v", "/var/lib/docker"])
    pod.up()
    s = pod.session()
    assert s.try_("replace", container=pod.create(pod.park(s)))["reason"] == "volume_not_carried_over"
    pod.undo(s)
    pod.check()
    volume = next(m["Name"] for m in pod.info()["Mounts"])
    pod.args = ["-v", f"{volume}:/var/lib/docker"]
    pod.recreate()
    pod.check()
    pod.delete()
    docker("volume", "rm", volume)


def case_full_quota():
    if not has_quota():
        return "no disk quota in this setup"
    pod = Pod().up()
    fill_quota(pod)
    s = pod.session()
    s.ask("replace", container=pod.create(pod.park(s)))
    s.ask("move")
    pod.undo(s)
    pod.recreate()
    assert_full_and_limited(pod)
    pod.sh("rm /full")
    pod.check()
    pod.delete()


def fill_quota(pod):
    pod.sh("head -c 4G /dev/zero > /full", ok=False)
    pod.sh("for i in $(seq 1 2000); do echo x > /renter/.x$i || break; done; rm -f /renter/.x*; cat /dev/zero >> /full", ok=False)
    hard, _, used = swap.ProjectQuota.of(swap.layer_of(pod.info())).get()
    assert hard - used < 128, (hard, used)


def disk_limit(pod):
    """The pod's own limit, plus the room a start needs for each time its disk was found full."""
    hard, soft, used = swap.ProjectQuota.of(swap.layer_of(pod.info())).get()
    room = swap.QUOTA_HEADROOM // 512
    assert hard == soft and hard - SIZE_MB * 2048 in (0, room, 2 * room), (hard, soft, used)
    return hard, used


def assert_full_and_limited(pod):
    hard, used = disk_limit(pod)
    assert hard > SIZE_MB * 2048 and hard - used < swap.QUOTA_HEADROOM // 512 + 2048, (hard, used)


def case_large():
    """100 GB (allocated, not written) and a million files: the move itself takes no longer. Sysbox changes the owner of
    every file at a stop, which can outlast docker stop's own wait of 30 s: an undo right then must wait for it too."""
    pod = Pod(quota=False).up()
    pod.sh("fallocate -l 100G /large; mkdir /files; cd /files; seq 1000000 | xargs touch")
    s = pod.session()
    pod.park(s)
    pod.undo(s)
    pod.check()
    pod.recreate()
    assert pod.sh("stat -c %s /large; ls -U /files | wc -l").split() == [str(100 << 30), "1000000"]
    assert pod.took["move"] < 1, pod.took
    pod.check()
    pod.delete()
    return "ok, " + ", ".join(f"{step} {seconds:.2f} s" for step, seconds in pod.took.items())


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
        for extra in (["-p", "127.0.0.1:18099:80"], ["--sysctl", "net.ipv4.gate_none=1"]):
            pod = Pod().up()
            s = pod.session()
            new = pod.create(pod.park(s), extra)
            s.ask("replace", container=new)
            s.ask("move")
            assert docker("start", new, ok=False).returncode != 0
            assert s.try_("started")["reason"] == "not_running"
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

    # another process holds the pod's lock
    s = pod.session()
    assert Session(pod, wait=1).first == {"ok": False, "reason": "locked", "retry": True}

    # the replacement comes from another image
    pod.park(s)
    other = pod.create(FLAT if docker("images", "-q", FLAT) else "debian:bookworm-slim")
    assert s.try_("replace", container=other)["reason"] in ("other_image_layers", "layer_format")
    assert s.ask("settle")["pod"] == pod.old
    docker("start", pod.name)
    pod.check()

    # somebody started the empty replacement before the move: it is not swapped under a running pod
    new = pod.create(pod.park(s))
    s.ask("replace", container=new)
    docker("start", new)
    assert s.try_("move")["reason"] == "container_running"
    assert s.ask("settle")["pod"] == pod.old
    docker("start", pod.name)
    pod.check()

    # nested Docker data beyond the disk limit: Sysbox cannot save it in the layer, so it would go with the old container
    if has_quota():
        pod.sh(f"head -c {(SIZE_MB + 200) << 20} /dev/zero > /var/lib/docker/big")
        refused = s.try_("replace", container=pod.create(pod.park(s)))
        assert refused["reason"] == "nested_docker_not_saved", refused
        pod.undo(s)
        assert pod.sh("stat -c %s /var/lib/docker/big") == str((SIZE_MB + 200) << 20)
        pod.sh("rm /var/lib/docker/big")
        pod.check()
        s = pod.session()

    # Sysbox without the wrapper that repairs owners after a failed start
    assert swap.repairs_owners(pod.info()), "install lium-sysbox-runc first"
    swap.OWNER_REPAIR_RUNTIME += "-not-there"
    try:
        swap.LayerSwap(pod.id).begin(pod.name, pod.name, "x")
        raise AssertionError("not refused")
    except swap.Refused as e:
        assert e.reason == "owner_repair_not_installed" and e.retry
    finally:
        swap.OWNER_REPAIR_RUNTIME = swap.OWNER_REPAIR_RUNTIME.removesuffix("-not-there")

    # an owner repair that was cut off: the layer stays at its path, whose next start finishes it
    layer = swap.layer_of(pod.info())
    docker("stop", "-t", "2", pod.name)
    suid = layer["upper"] + "/renter/suid"
    pending = Path(swap.OWNER_REPAIRS, f"pending-{hashlib.sha256(layer['upper'].encode()).hexdigest()[:16]}.jsonl")
    pending.parent.mkdir(exist_ok=True)
    pending.write_text(json.dumps({"p": suid, "m": 0o4755, "c": None}) + "\n")
    os.chmod(suid, 0o755)
    refused = s.try_("begin", name=pod.name, container=pod.info()["Id"], token="x")
    assert refused["reason"] == "owner_repair_pending" and refused["retry"], refused
    assert not os.path.exists(f"{swap.JOURNALS}/{pod.id}.json")
    docker("start", pod.name)
    assert not pending.exists()
    pod.check()
    s.close()
    pod.recreate()
    pod.check()
    pod.delete()


# --- crashes -------------------------------------------------------------------------------------------------------

POINTS = ["journal", "parked", "creating", "created", "replaced", "full_parked", "full_raised", "links", "moved",
          "started", "settling", "removed", "exchanged_synced", "exchanged"]


def bring_to(pod, point, die):
    """One recreate inside this process, cut off by die() at the point."""
    lock = open(f"{swap.LOCKS}/lium-pod-layer-swap.{pod.id}", "a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    job = swap.LayerSwap(pod.id)

    def after(function, when=lambda n: True, sync=False):
        original, calls = getattr(*function), []

        def wrapped(*args, **kw):
            result = original(*args, **kw)
            calls.append(1)
            if when(len(calls)):
                if sync:
                    os.sync()
                die()
            return result
        setattr(*function, wrapped)

    pod.old = pod.info()["Id"]
    if point == "journal":
        after((job, "save"))
    image = job.begin(pod.name, pod.old, f"{pod.id}-{pod.round + 1}")["image"]
    docker("rename", pod.name, f"{pod.name}__kept_1")
    docker("stop", "-t", "2", pod.old)
    if point in ("parked", "full_parked"):
        die()
    if point == "creating":
        pod.create(image, background=True)
        time.sleep(0.05)
        die()
    new = pod.create(image)
    if point == "created":
        die()
    job.replace(new)
    if point == "replaced":
        die()
    if point == "full_raised":
        after((swap.ProjectQuota, "limit"))
    if point.startswith("exchanged"):
        after((swap, "exchange"), sync=point.endswith("synced"))
    if point == "links":
        original = swap.overwrite

        def first_only(path, text):
            changed = swap.read(path) != text
            original(path, text)
            if changed:
                die()
        swap.overwrite = first_only
    job.move()
    assert point != "full_raised", "the limit was not raised"
    if point == "moved":
        die()
    docker("start", new)
    if point == "started":
        die()
    job.started()
    if point == "settling":
        after((job, "holder"))
    if point == "removed":
        after((swap, "remove"))
    job.settle()
    raise AssertionError(f"{point} was never reached")


def points():
    overlay2 = docker("info", "-f", "{{.Driver}}") == "overlay2"
    return [p for p in POINTS if (has_quota() or not p.startswith("full")) and (overlay2 or p != "links")]


def recovered(pod, point, then_delete):
    if then_delete:
        pod.delete()
        return
    s = pod.session()  # recovery is the first thing the next process does
    assert s.first["pod"], s.first
    s.close()
    docker("start", pod.name)
    if point.startswith("full"):
        assert_full_and_limited(pod)
        pod.sh("rm /full")
    pod.check()
    pod.round = int(pod.sh("echo $ROUND"))
    pod.recreate()
    pod.check()
    pod.delete()


def case_validator_killed():
    for point in points():
        for then_delete in (False, True):
            pod = Pod().up()
            if point.startswith("full"):
                fill_quota(pod)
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
            if point.startswith("full"):
                fill_quota(pod)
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
