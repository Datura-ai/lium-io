"""Give a pod's replacement container the files of the pod's old container (DAH-8672).

A platform recreate needs a new container, and a new container starts with an empty writable layer. This program runs on
the node, in the host's mount namespace, and exchanges the two stopped containers' layer directories in one rename: no
file is copied, so it takes the same time for 1 GB and 1 TB. A = the renter's container, B = its replacement.

One process serves one recreate and holds the pod's lock for as long as it lives. It reads one JSON object per line on
stdin and answers each with one JSON line: begin -> (caller stops A, creates B) -> replace -> move -> (caller starts
B) -> started -> settle. On any failure the caller sends move_back, starts A, then sends settle. A journal on disk is
written before each step, and the next process for the pod finishes whatever a crash left.

The one fact every step relies on: the container whose path holds A's original directory (its inode) is the pod.
"""
import ctypes
import fcntl
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time

JOURNALS = "/var/lib/lium-pod-layer-swap"
LOCKS = "/run/lock"
VALIDATOR_STARTS = "/var/lib/lium_validator_starts"
# lium-sysbox-layer-reset's journals of an unfinished owner repair, named after the layer's path, and its wrapper's log
OWNER_REPAIRS = "/var/lib/lium-sysbox-layer-reset"
OWNER_REPAIR_LOG = "/var/log/lium/sysbox-runc.jsonl"
OWNER_REPAIR_RUNTIME = "/usr/local/sbin/lium-sysbox-runc"
TOKEN_LABEL = "io.lium.create-token"
CONTAINERD = "/run/containerd/containerd.sock"
DOCKER_TIMEOUT = 120
FILES_TIMEOUT = 3600  # a layer with millions of files: its removal, and Sysbox's owner change after a stop
NAME_HELD_TIMEOUT = 600  # dockerd may still be registering a create whose caller died
QUOTA_HEADROOM = 16 << 20  # Docker cannot mount a layer whose quota is used up


class Refused(Exception):
    """This recreate cannot keep the files; nothing was changed by the step. `retry`: the reason can go away by itself."""

    def __init__(self, reason, detail="", retry=False):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail, self.retry = reason, detail, retry


class DockerError(Exception):
    pass


def docker(*args, timeout=DOCKER_TIMEOUT):
    r = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise DockerError(f"docker {args[0]}: {r.stderr.strip()[-300:]}")
    return r.stdout


def inspect(container):
    """None only when Docker says there is no such container."""
    try:
        return json.loads(docker("container", "inspect", container))[0]
    except DockerError as e:
        if "no such container" in str(e).lower():
            return None
        raise


def remove(container):
    try:
        docker("rm", "-fv", container, timeout=FILES_TIMEOUT)
    except DockerError as e:
        if "no such container" not in str(e).lower():
            raise


def read(path):
    with open(path) as f:
        return f.read()


def fsync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def exchange(one, other):
    # the layer directory itself, never the diff inside it: with disk quotas the two diffs belong to different XFS
    # projects and the kernel refuses to exchange those (EXDEV). No mv --exchange before coreutils 9.5.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renameat2(-100, os.fsencode(one), -100, os.fsencode(other), 2) != 0:  # AT_FDCWD, RENAME_EXCHANGE
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), one, None, other)


def overwrite(path, text):
    # in place and of equal length, so a layer with no disk quota left can still be written
    if read(path) == text:
        return
    with open(path, "r+") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def layer_of(info):
    """Where the container's writable layer is, with what overlay2 keeps in it about its own path."""
    driver = (info.get("GraphDriver") or {}).get("Name") or "overlayfs"
    if driver == "overlay2":
        path = os.path.dirname(info["GraphDriver"]["Data"]["UpperDir"])
        layer = {"dir": path, "upper": path + "/diff", "link": read(path + "/link"), "lower": read(path + "/lower"),
                 "options": ""}
        lowers = layer["lower"].split(":")
    elif driver == "overlayfs":  # Docker's containerd image store: the snapshot's key is the container id
        address = (json.loads(docker("info", "-f", "{{json .}}")).get("Containerd") or {}).get("Address") or CONTAINERD
        r = subprocess.run(["ctr", "--address", address, "-n", "moby", "snapshots", "--snapshotter", "overlayfs",
                            "mounts", "/", info["Id"]], capture_output=True, text=True, timeout=DOCKER_TIMEOUT)
        found = dict(re.findall(r"(upperdir|lowerdir)=([^,\n]+)", r.stdout))
        if r.returncode != 0 or len(found) != 2:
            raise Refused("layer_not_found", f"ctr exited {r.returncode}: {r.stderr.strip()[-200:]}")
        layer = {"dir": os.path.dirname(found["upperdir"]), "upper": found["upperdir"], "options": r.stdout.strip()}
        lowers = found["lowerdir"].split(":")
    else:
        raise Refused("storage_driver", driver)
    # the first lower layer is the container's own (its /etc/hosts and the like); the rest is the image
    return {**layer, "id": info["Id"], "ino": os.stat(layer["dir"]).st_ino, "image_layers": lowers[1:]}


def live_mount(layer):
    """The overlay options while the layer is mounted, else None. Docker may give the upper dir relative to its store."""
    tail = "/" + "/".join(layer["upper"].split("/")[-2:])
    for line in read("/proc/self/mountinfo").splitlines():
        found = re.search(r" - overlay \S+ (.*upperdir=([^,\s]+).*)", line)
        if found and ("/" + found.group(2)).endswith(tail):
            return found.group(1)
    return None


def overlay_feature(options):
    """An overlay feature that ties a layer to its path or its lower layers, or None. An option not given is the kernel's."""
    for name in ("metacopy", "redirect_dir", "index"):
        given = re.search(rf"(?:^|[,\s]){name}=(\w+)", options)
        try:
            value = given.group(1) if given else read(f"/sys/module/overlay/parameters/{name}").strip()
        except FileNotFoundError:
            continue  # this kernel does not have it
        if value not in ("off", "N", "follow", "nofollow"):
            return f"{name}={value}"
    return None


def owner_repair_pending(layer):
    name = hashlib.sha256(layer["upper"].encode()).hexdigest()[:16]
    return any(os.path.exists(f"{OWNER_REPAIRS}/{f}") for f in (f"pending-{name}.jsonl", "pending.jsonl"))


def under_sysbox(info):
    return info["HostConfig"].get("Runtime") == "sysbox-runc"


def repairs_owners(info):
    runtimes = json.loads(docker("info", "-f", "{{json .Runtimes}}")) or {}
    return (runtimes.get(info["HostConfig"]["Runtime"]) or {}).get("path") == OWNER_REPAIR_RUNTIME


def sysbox_log(container):
    """What sysbox-mgr said about a container since its last start, newest line first. Nothing: it does not know it."""
    unit = subprocess.run(["systemctl", "show", "--property=InvocationID", "--value", "sysbox-mgr"],
                          capture_output=True, text=True, timeout=DOCKER_TIMEOUT).stdout.strip()
    if not unit:
        return []
    r = subprocess.run(["journalctl", "--quiet", "--no-pager", "--output=cat", "--reverse", "--lines=50",
                        f"--grep={container[:12]}", f"_SYSTEMD_INVOCATION_ID={unit}"],
                       capture_output=True, text=True, timeout=DOCKER_TIMEOUT)
    lines = r.stdout.splitlines()
    start = next((n for n, line in enumerate(lines) if re.search(r"\bregistered (new )?container", line)), len(lines))
    return lines[:start + 1]


def wait_for_sysbox(container):
    """docker stop returns after 30 s even if sysbox-mgr is not done: it still gives each file back to uid 0, by path, and
    then saves the pod's nested Docker data. Until it is done the layer must not move, and the container cannot start."""
    deadline = time.monotonic() + FILES_TIMEOUT
    while (said := sysbox_log(container)) and "unregistered container" not in said[0]:
        if time.monotonic() > deadline:
            raise Refused("still_stopping", container, retry=True)
        time.sleep(1)
    return said


class ProjectQuota:
    """The XFS project quota Docker sets on an overlay2 layer (--storage-opt size); limits and use in 512-byte blocks."""

    LAYOUT = "=bbHI6Q56x"  # struct fs_disk_quota, 112 bytes: version, flags, fieldmask, id, hard, soft, 2 inode limits, blocks, inodes

    def __init__(self, device, project):
        self.device, self.project = device, project

    @classmethod
    def of(cls, layer):
        device = os.path.dirname(layer["dir"]) + "/backingFsBlockDev"  # Docker makes it where it can set quotas
        if not os.path.exists(device):
            return None
        fd = os.open(layer["dir"], os.O_RDONLY)
        try:
            project = struct.unpack("=5I8x", fcntl.ioctl(fd, 0x801C581F, bytes(28)))[3]  # FS_IOC_FSGETXATTR
        finally:
            os.close(fd)
        return cls(device, project) if project else None

    def _call(self, command, data):
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.quotactl(ctypes.c_int(command << 8 | 2), os.fsencode(self.device), self.project, data) != 0:  # PRJQUOTA
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), self.device)

    def get(self):
        """(hard limit, soft limit, used)"""
        data = ctypes.create_string_buffer(112)
        self._call(0x5803, data)  # Q_XGETQUOTA
        fields = struct.unpack(self.LAYOUT, data.raw)
        return fields[4], fields[5], fields[8]

    def limit(self, hard, soft):
        fields = (1, 2, 4 | 8, self.project, hard, soft, 0, 0, 0, 0)  # FS_PROJ_QUOTA; FS_DQ_BSOFT | FS_DQ_BHARD
        self._call(0x5804, ctypes.create_string_buffer(struct.pack(self.LAYOUT, *fields), 112))  # Q_XSETQLIM
        if self.get()[:2] != (hard, soft):
            raise OSError(f"the disk limit of project {self.project} did not change")


class LayerSwap:
    def __init__(self, pod_id):
        self.path = f"{JOURNALS}/{pod_id}.json"
        self.moved_at = 0.0
        try:
            self.journal = json.loads(read(self.path))
        except FileNotFoundError:
            self.journal = None

    def save(self):
        os.makedirs(JOURNALS, mode=0o700, exist_ok=True)
        with open(self.path + ".new", "w") as f:
            json.dump(self.journal, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(self.path + ".new", self.path)
        fsync(JOURNALS)

    def begin(self, name, container, token):
        """Before A is stopped: refuse what can be known now, then write the journal and stop Docker restarting A."""
        info = inspect(container)
        if info is None:
            raise Refused("container_missing", container)
        layer = layer_of(info)
        self._check(info, layer, stopped=False)
        self.journal = {"name": name, "token": token, "a": layer, "b": None,
                        "restart": info["HostConfig"].get("RestartPolicy") or {}}
        self.save()
        docker("update", "--restart=no", layer["id"])
        # the replacement is created from exactly this image, so its lower layers are A's
        return {"image": info["Image"], "storage_opt": info["HostConfig"].get("StorageOpt") or {}}

    def replace(self, container):
        """B exists, not started: write it down, then check that the two layers can trade places."""
        info = inspect(container)
        if info is None:
            raise Refused("replacement_missing", container)
        if (info["Config"].get("Labels") or {}).get(TOKEN_LABEL) != self.journal["token"]:
            raise Refused("replacement_unknown", container)
        b = self.journal["b"] = layer_of(info)
        self.save()
        a = self.journal["a"]
        old = inspect(a["id"])
        self._check(old, a)
        self._check(info, b)
        # an image's VOLUME and the pod's inner Docker data are in volumes with no name of their own: they go with A
        mounted = {m.get("Name") for m in info["Mounts"]}
        lost = [m["Destination"] for m in old["Mounts"]
                if re.fullmatch("[0-9a-f]{64}", m.get("Name") or "") and m["Name"] not in mounted]
        if lost:
            raise Refused("volume_not_carried_over", " ".join(lost))
        if under_sysbox(old):
            said = wait_for_sysbox(a["id"])
            if not said:
                raise Refused("stop_unconfirmed", a["id"])
            unsaved = [line for line in said if "sync-out" in line]
            if unsaved:
                # more than the disk limit allows: Sysbox keeps it outside the layer, and it goes with the old container
                raise Refused("nested_docker_not_saved", unsaved[0][-300:])
        if under_sysbox(old) and not under_sysbox(info) and os.stat(a["upper"]).st_uid != 0:
            raise Refused("layer_owner", "in Sysbox's range, and the replacement does not run under Sysbox")
        if os.stat(a["dir"]).st_dev != os.stat(b["dir"]).st_dev:
            raise Refused("other_filesystem")
        if a["image_layers"] != b["image_layers"]:
            raise Refused("other_image_layers")
        if any(len(a.get(k, "")) != len(b.get(k, "")) for k in ("link", "lower")):
            raise Refused("layer_format")

    def _check(self, info, layer, stopped=True):
        state = info["State"]
        if stopped and (state["Running"] or state.get("Pid")):
            raise Refused("container_running", layer["id"], retry=True)
        if stopped:
            wait_for_sysbox(layer["id"])
        mount = live_mount(layer)
        if stopped and mount:
            raise Refused("layer_mounted", layer["id"], retry=True)
        feature = overlay_feature(mount or layer["options"])
        if feature:
            raise Refused("overlay_feature", feature)
        if owner_repair_pending(layer):
            # the repair finishes at this path only: moved away, setuid bits and capabilities would stay stripped
            raise Refused("owner_repair_pending", layer["id"], retry=True)
        if under_sysbox(info) and not repairs_owners(info):
            # a start that fails in Sysbox leaves the files in the pod's uid range; only this wrapper moves them back
            raise Refused("owner_repair_not_installed", retry=True)

    def holder(self):
        """'a' or 'b': whose path has the renter's directory. Anything else is not guessed at."""
        for side in ("a", "b"):
            layer = self.journal[side]
            try:
                if layer and os.stat(layer["dir"]).st_ino == self.journal["a"]["ino"]:
                    return side
            except FileNotFoundError:
                pass
        raise RuntimeError("the renter's layer is at neither path; nothing was changed")

    def write_links(self):
        """overlay2's link and lower name the directory they are in, so they stay with the path, not with the files."""
        layers = [x for x in (self.journal["a"], self.journal["b"]) if x and os.path.isdir(x["dir"])]
        for layer in layers:
            for name in ("link", "lower"):
                if name in layer:
                    overwrite(f"{layer['dir']}/{name}", layer[name])
            fsync(layer["dir"])
        for parent in {os.path.dirname(x["dir"]) for x in layers}:
            fsync(parent)

    def move(self, to="b"):
        """Put the renter's directory at this container's path, whatever was done before. Both must be stopped."""
        for side in ("a", "b"):
            layer = self.journal[side]
            info = inspect(layer["id"])
            if info is not None:
                self._check(info, layer)
            elif live_mount(layer) or owner_repair_pending(layer):
                raise Refused("layer_mounted", layer["id"], retry=True)
        if self.holder() != to:
            exchange(self.journal["a"]["dir"], self.journal["b"]["dir"])
        self.write_links()
        if to == "b":
            # which files the pod's own start wrote, not the renter: the next stop reads it by container id
            starts = f"{VALIDATOR_STARTS}/{self.journal['a']['id']}"
            if os.path.exists(starts):
                shutil.copyfile(starts, f"{VALIDATOR_STARTS}/{self.journal['b']['id']}")
        self._let_it_start(self.journal[to])
        self.moved_at = time.time()

    def move_back(self):
        if self.journal["b"]:
            self.move(to="a")
        else:
            self._let_it_start(self.journal["a"])

    def _let_it_start(self, layer):
        """A start needs Sysbox to be done with the last stop, and room on a full disk. The limit stays raised: every
        later start needs that room again."""
        wait_for_sysbox(layer["id"])
        quota = ProjectQuota.of(layer)
        if quota is None:
            return
        extra = QUOTA_HEADROOM // 512
        hard, soft, used = quota.get()
        if hard and hard - used < extra:
            quota.limit(hard + extra, soft and soft + extra)

    def started(self):
        """The caller's docker start of the pod returned: it proves nothing about the files' owners under Sysbox."""
        layer = self.journal[self.holder()]
        info = inspect(layer["id"])
        if info is None or not info["State"]["Running"]:
            raise Refused("not_running", layer["id"])
        if under_sysbox(info):
            base = int(read(f"/proc/{info['State']['Pid']}/uid_map").split()[1])
            owner = os.stat(layer["upper"]).st_uid
            if owner not in (0, base) or owner_repair_pending(layer) or self._owners_unresolved(layer["id"]):
                raise Refused("owners_not_repaired", f"{owner}, the pod's range starts at {base}")

    def _owners_unresolved(self, container):
        try:
            lines = read(OWNER_REPAIR_LOG).splitlines()
        except FileNotFoundError:
            return False
        since = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.moved_at))
        events = [json.loads(line) for line in lines if line.startswith("{") and line.endswith("}")]
        return any(e["container"] == container and e["at"] >= since and e["event"] == "unresolved" for e in events)

    def settle(self):
        """Whoever holds the files is the pod: it gets the name and the restart policy, the other container goes, and so
        does the journal. The end of a recreate, of its undo, and of one a crash cut off. Safe to run again."""
        if not self.journal:
            return {"pod": None}
        journal = self.journal
        self.write_links()  # before any removal: Docker removes a layer by what its link says
        side = self.holder()
        if side == "b" and inspect(journal["b"]["id"]) is None and inspect(journal["a"]["id"]):
            self.move(to="a")  # a power cut can lose the replacement's record in Docker but not its directory
            side = "a"
        pod = journal[side]["id"]
        if not inspect(pod)["State"]["Running"]:
            self._let_it_start(journal[side])
        if side == "b":
            remove(journal["a"]["id"])
        deadline = time.monotonic() + NAME_HELD_TIMEOUT
        while True:
            if side == "a":
                ours = docker("ps", "-aq", "--no-trunc", "--filter", f"label={TOKEN_LABEL}={journal['token']}").split()
                for replacement in set(ours) - {pod}:
                    remove(replacement)
            if inspect(pod)["Name"] == "/" + journal["name"]:
                break
            try:
                # taking the name also proves that no create of the replacement is still under way
                docker("rename", pod, journal["name"])
                break
            except DockerError as e:
                if "already in use" not in str(e):
                    raise
                if time.monotonic() > deadline:
                    raise Refused("name_held", journal["name"], retry=True) from e
            time.sleep(2)
        policy = journal["restart"]
        retries = f":{policy['MaximumRetryCount']}" if policy.get("MaximumRetryCount") else ""
        docker("update", f"--restart={policy.get('Name') or 'no'}{retries}", pod)
        os.remove(self.path)
        fsync(JOURNALS)
        self.journal = None
        return {"pod": pod, "kept_by": side}


def main(pod_id, wait):
    if not re.fullmatch(r"[\w.-]+", pod_id):
        sys.exit("bad pod id")
    lock = open(f"{LOCKS}/lium-pod-layer-swap.{pod_id}", "a")
    deadline = time.monotonic() + float(wait)
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic() >= deadline:
                print(json.dumps({"ok": False, "reason": "locked", "retry": True}), flush=True)
                return
            time.sleep(0.2)
    swap = None

    def answer(call):
        try:
            reply = {"ok": True, **(call() or {})}
        except Refused as e:
            reply = {"ok": False, "reason": e.reason, "detail": e.detail, "retry": e.retry}
        except Exception as e:  # noqa: BLE001 - unknown state: the journal stays for the next process
            reply = {"ok": False, "reason": "error", "detail": f"{type(e).__name__}: {e}"[:500], "retry": True}
        print(json.dumps(reply), flush=True)
        return reply["ok"]

    def recover():
        nonlocal swap
        swap = LayerSwap(pod_id)
        return swap.settle()

    if not answer(recover):
        return
    for line in sys.stdin:  # ends with the caller's connection, and the lock with it
        request = json.loads(line)
        operation = request.pop("do")
        if operation not in ("begin", "replace", "move", "move_back", "started", "settle"):
            sys.exit(f"unknown operation {operation}")
        answer(lambda: getattr(swap, operation)(**request))


if __name__ == "__main__":
    main(*sys.argv[1:3])
