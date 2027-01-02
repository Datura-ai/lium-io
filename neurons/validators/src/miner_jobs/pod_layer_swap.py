"""Give a pod's replacement container the files of the pod's old container (DAH-8672).

A platform recreate needs a new container, and a new container starts with an empty writable layer. This helper runs on
the node and exchanges the two stopped containers' layer directories in one rename: no file is copied, so it takes the
same time for 1 GB and 1 TB. A = the renter's container, B = its replacement.

One process serves one recreate and makes every change on the host. It reads one JSON object per line on stdin and
answers each with one JSON line: prepare -> park -> create -> exchange -> start -> (the caller mounts the volume, starts
sshd, checks the pod) -> commit. On any failure the caller sends undo, or delete when the pod's delete came meanwhile.
When the caller's connection ends, the step under way still ends first, and only then the pod's lock is free.

Recovery, the first step of every process, needs two facts: the decision in the journal, and the path that holds A's
original directory (its inode). PREPARED is undone, COMMITTED makes B the pod, DELETING removes both. When Docker no
longer knows one of the two, the other is the pod.

It runs in the executor's container, which every executor release replaces: files are reached through /proc/1/root and
the host's own programs run in the host's mount namespace. Arguments: pod id, seconds to wait for the lock, recover or
delete, and the text of lium-sysbox-layer-reset.
"""
import ctypes
import fcntl
import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.parse

HOST = "/proc/1/root"
JOURNALS = HOST + "/var/lib/lium-pod-layer-swap"
OWNER_REPAIR_UNFINISHED = HOST + "/var/lib/lium-sysbox-layer-reset/pending.jsonl"  # the boot repair of every layer was cut off
TOKEN_LABEL = "io.lium.create-token"
DOCKER_SOCKET = "/var/run/docker.sock"
CONTAINERD = "/run/containerd/containerd.sock"
# on the host, as the journal: two executor containers must not both have it. Every start and remount holds it shared
LOCKS = HOST + "/run/lock/lium-pod-start."
DOCKER_TIMEOUT = 120
FILES_TIMEOUT = 1800  # Sysbox writes the owner of each file at every stop and start: minutes on a slow disk
FREE_READS = 3
PATH_MAX = 4096
SYSBOX_KERNEL = (5, 19)
START_NEEDS = 1 << 20  # Docker makes directories in the layer at each start and cannot with a used-up disk limit
LOST = "the renter's layer is at neither path; nothing was changed"
lock = None
repair_program = ""


class Refused(Exception):
    """This recreate cannot keep the files. `retry`: the reason can go away by itself."""

    def __init__(self, reason, detail="", retry=False):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail, self.retry = reason, detail, retry


class DockerError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class DockerConnection(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(DOCKER_SOCKET)


def docker(method, path, body=None, timeout=DOCKER_TIMEOUT, **query):
    connection = DockerConnection("docker", timeout=timeout)
    try:
        connection.request(method, f"{path}?{urllib.parse.urlencode(query)}", None if body is None else json.dumps(body),
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        data = response.read()
    finally:
        connection.close()
    if response.status >= 400:
        raise DockerError(response.status, data.decode(errors="replace").strip())
    return json.loads(data) if data else None


def inspect(container):
    """None only when Docker says there is no such container."""
    try:
        return docker("GET", f"/containers/{container}/json")
    except DockerError as e:
        if e.status == 404:
            return None
        raise


def running(info):
    return bool(info["State"]["Running"] or info["State"].get("Pid"))


def rename(container, name):
    if inspect(container)["Name"] != "/" + name:
        docker("POST", f"/containers/{container}/rename", name=name)


def restart_policy(container, policy):
    docker("POST", f"/containers/{container}/update", {"RestartPolicy": policy})


def remove(container):
    """False when Docker does not know the container."""
    try:
        docker("DELETE", f"/containers/{container}", timeout=FILES_TIMEOUT, v=1, force=1)
        return True
    except DockerError as e:
        if e.status == 404:
            return False
        raise


def stop(container):
    """Until Docker says it is stopped. A pod with Docker inside often fails the first stop, so it is asked again; its
    processes are never killed directly, which would leave Sysbox in the middle of its work."""
    deadline = time.monotonic() + FILES_TIMEOUT
    while True:
        try:
            docker("POST", f"/containers/{container}/stop", timeout=max(1, deadline - time.monotonic()), t=10)
        except (DockerError, TimeoutError):
            pass  # what Docker says of the container decides
        info = inspect(container)
        if info is None or not running(info):
            return
        if time.monotonic() > deadline:
            raise Refused("stop_unconfirmed", container, retry=True)
        time.sleep(2)


def read(path):
    with open(path) as f:
        return f.read()


def fsync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def swap_directories(one, other):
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


def on_host(*command, timeout=DOCKER_TIMEOUT):
    # it keeps the lock: a repair outlives a killed helper
    return subprocess.run(["nsenter", "-t", "1", "-m", "--", *command], capture_output=True, text=True, timeout=timeout,
                          pass_fds=[lock.fileno()] if lock else [])


def snapshots(*args):
    """Docker's containerd image store: a container's layer is the snapshot whose key is the container id."""
    address = (docker("GET", "/info").get("Containerd") or {}).get("Address") or CONTAINERD
    r = on_host("ctr", "--address", address, "-n", "moby", "snapshots", "--snapshotter", "overlayfs", *args)
    if r.returncode != 0 and "not found" not in r.stderr:
        raise Refused("layer_unreadable", f"ctr exited {r.returncode}: {r.stderr.strip()[-200:]}", retry=True)
    return r.stdout


def layer_of(info):
    """Where the container's writable layer is, with what overlay2 keeps in it about its own path."""
    driver = (info.get("GraphDriver") or {}).get("Name") or "overlayfs"
    if driver == "overlay2":
        upper = info["GraphDriver"]["Data"]["UpperDir"]
    elif driver == "overlayfs":
        found = dict(re.findall(r"(upperdir|lowerdir)=([^,\n]+)", snapshots("mounts", "/", info["Id"])))
        if len(found) != 2:
            raise Refused("layer_unreadable", "no snapshot of the container", retry=True)
        upper = found["upperdir"]
    else:
        raise Refused("storage_driver", driver)
    # the real path: a store behind an absolute link is not reached through /proc/1/root
    path = HOST + os.path.dirname(on_host("readlink", "-e", upper).stdout.rstrip("\n"))
    if path == HOST:
        raise Refused("layer_unreadable", "the container's layer directory is missing", retry=True)
    layer = {"dir": path, "upper": upper}
    if driver == "overlay2":
        layer |= {"link": read(path + "/link"), "lower": read(path + "/lower")}
    lowers = (layer["lower"] if driver == "overlay2" else found["lowerdir"]).split(":")
    # the first lower layer is the container's own (its /etc/hosts and the like); the rest is the image
    return {**layer, "id": info["Id"], "ino": os.stat(layer["dir"]).st_ino, "image_layers": lowers[1:]}


def own_volumes(info):
    """The volumes Docker made for the image's VOLUME paths or a mount without a source, by path. The name is
    64 hex digits, like the validator's ANON_VOLUME_NAME_PATTERN: its node check removes such a volume once no container has it."""
    return {m["Destination"]: m for m in info.get("Mounts") or ()
            if m["Type"] == "volume" and re.fullmatch("[0-9a-f]{64}", m["Name"])}


def drop_layer(layer):
    """A layer Docker lost track of: a power cut can lose a container's record but not its directory."""
    if "link" not in layer:
        for key in (layer["id"], layer["id"] + "-init"):
            snapshots("rm", key)
        return
    links = os.path.dirname(layer["dir"]) + "/l/"
    for directory, link in ((layer["dir"], layer["link"]), (layer["dir"] + "-init", layer["lower"].split(":")[0][2:])):
        shutil.rmtree(directory, ignore_errors=True)
        if os.path.lexists(links + link):
            os.remove(links + link)


def mounted(layer):
    uppers = re.findall(r" - overlay \S+ \S*?upperdir=([^,\s]+)", read("/proc/1/mountinfo"))
    # Docker mounts with a path relative to its store when the options are long
    return any(upper == layer["upper"] or layer["upper"].endswith("/" + upper) for upper in uppers)


def open_in_sysbox():
    """Every path sysbox-mgr has open. It walks a stopped pod's layer with a directory of it open all the time."""
    paths = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            if read(f"/proc/{pid}/comm").strip() == "sysbox-mgr":
                for fd in os.listdir(f"/proc/{pid}/fd"):
                    try:
                        paths.append(os.readlink(f"/proc/{pid}/fd/{fd}"))
                    except FileNotFoundError:
                        pass  # closed since the listing
        except (FileNotFoundError, ProcessLookupError):
            pass  # ended since the listing
    return paths


def wait_free(*layers):
    """Docker says exited before Sysbox has given every file its owner back, and an exchange or a repair meanwhile leaves
    wrong owners. A layer is free when its container is stopped and sysbox-mgr has nothing open in it or in the volumes
    Docker made for that container, three times."""
    deadline = time.monotonic() + FILES_TIMEOUT
    reads = 0
    while True:
        for layer in layers:
            info = inspect(layer["id"])
            if info is not None and running(info):
                raise Refused("container_running", layer["id"], retry=True)
        paths = open_in_sysbox()
        # the volumes too: B's start changes the same files' owners. The gate's case `large` prints what the wait costs
        busy = [x["dir"] for x in layers if any(p.startswith(x["dir"][len(HOST):] + "/")
                                                or any(name in p for name in x.get("volumes", ())) for p in paths)]
        reads = 0 if busy else reads + 1
        if reads == FREE_READS:
            break
        if time.monotonic() > deadline:
            raise Refused("in_use_by_sysbox", busy[0] if busy else "", retry=True)
        time.sleep(1)
    for layer in layers:
        if mounted(layer):
            raise Refused("layer_mounted", layer["id"], retry=True)


def repair_owners(layer):
    """A stopped layer whose files are still in Sysbox's uid range gets its owners back, each entry looked at: Sysbox
    changes the top directory first, so that one proves nothing."""
    r = on_host("python3", "-I", "-c", repair_program, "--layer", layer["upper"], timeout=FILES_TIMEOUT)
    if r.returncode not in (0, 10):  # nothing to do, shifted back
        said = (r.stdout.strip() or r.stderr.strip())[-300:]
        raise Refused("owners_not_repaired", said, retry="several slices" not in said)


def under_sysbox(info):
    return info["HostConfig"].get("Runtime") == "sysbox-runc"


class LayerSwap:
    def __init__(self, pod_id):
        self.path = f"{JOURNALS}/{pod_id}.json"
        self.staging = f"layer_swap_new_{pod_id}"  # B has the pod's name only while it has the files
        try:
            self.journal = json.loads(read(self.path))
        except FileNotFoundError:
            self.journal = None

    def save(self, **changes):
        journal = {**(self.journal or {}), **changes}
        os.makedirs(JOURNALS, mode=0o700, exist_ok=True)
        with open(self.path + ".new", "w") as f:
            json.dump(journal, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(self.path + ".new", self.path)
        fsync(JOURNALS)
        self.journal = journal

    def forget(self):
        os.remove(self.path)
        fsync(JOURNALS)
        self.journal = None

    def prepare(self, names, kept_prefix, token):
        """Find A, the first of `names` or else the newest container named `kept_prefix`..., and refuse what can be known
        while it is untouched. No container at all: nothing is journaled and the pod starts from its image."""
        ids = {name[1:]: c["Id"] for c in docker("GET", "/containers/json", all=1) for name in c["Names"]}
        kept = max((name for name in ids if name.startswith(kept_prefix)), default=None)
        container = next((ids[name] for name in [*names, kept] if name in ids), None)
        if container is None:
            return {"container": None}
        info = inspect(container)
        kernel = os.uname().release
        if under_sysbox(info) and tuple(map(int, re.findall(r"\d+", kernel)[:2])) < SYSBOX_KERNEL:
            # Sysbox can run a pod on a copy of its layer there and deletes that copy with the container or at its own stop
            raise Refused("kernel_too_old", kernel)
        layer = layer_of(info)
        try:
            docker("GET", f"/images/{info['Image']}/json")
        except DockerError as e:
            if e.status == 404:
                raise Refused("image_gone", info["Image"]) from e
            raise
        # on XFS this is what the layer's own disk limit leaves
        files = layer["dir"] + "/" + os.path.basename(layer["upper"])
        space = os.statvfs(files)
        if space.f_bavail * space.f_frsize < START_NEEDS:
            raise Refused("no_space", "the pod's disk is full, so no container can start on it")
        if under_sysbox(info) and os.path.exists(OWNER_REPAIR_UNFINISHED):
            raise Refused("owner_repair_unfinished", retry=True)
        if under_sysbox(info):
            # Sysbox changes the owner of every file and fails at a path this long: at a stop, after which it never starts
            # this container again, and at a start, so at the replacement's too
            too_long = on_host("env", "LC_ALL=C", "find", layer["upper"], "-path", "?" * PATH_MAX + "*", "-printf", "x",
                               "-quit", timeout=FILES_TIMEOUT)
            if too_long.stdout:
                raise Refused("path_too_long", f"with the layer's own path a file has {PATH_MAX} bytes or more")
        # by name, which is part of the path with every driver: Docker gives no Source for a volume a plugin made
        layer["volumes"] = [volume["Name"] for volume in own_volumes(info).values()]
        self.save(decision="PREPARED", name=names[0], token=token, a=layer, b=None, creating=False, parking=False,
                  restart=info["HostConfig"].get("RestartPolicy") or {"Name": "no"}, sysbox=under_sysbox(info))
        return {"container": container, "image": info["Image"],
                "disk_limit": (info["HostConfig"].get("StorageOpt") or {}).get("size")}

    def park(self, aside):
        """Take A off its name, to one no sweep removes, and stop it; its layer is then free and every file has its own
        owner."""
        a = self.journal["a"]
        self.save(parking=True)
        restart_policy(a["id"], {"Name": "no"})
        rename(a["id"], aside)
        stop(a["id"])
        wait_free(a)
        if self.journal["sysbox"]:
            repair_owners(a)

    def create(self, version, config):
        """B, not started, from the body of a Docker API create call. Its image and disk limit are A's."""
        a = self.journal["a"]
        old = inspect(a["id"])
        if config["Labels"].get(TOKEN_LABEL) != self.journal["token"]:
            raise Refused("token")
        host = {**config["HostConfig"], "RestartPolicy": {"Name": "no"}, "StorageOpt": old["HostConfig"].get("StorageOpt")}
        volumes = own_volumes(old)
        # Docker deletes these with A unless B has them too, and B would get new empty ones. Only these, not VolumesFrom:
        # that would also bring back a Volume the renter detaches with this recreate.
        # A mount without a source asks for a new empty volume (a Sysbox pod's capped /var/lib/docker): A's replaces it
        host["Mounts"] = [m for m in host.get("Mounts") or () if m.get("Source") or m["Target"] not in volumes]
        binds = host.get("Binds") or []
        taken = {bind.split(":")[1] for bind in binds} | {mount["Target"] for mount in host["Mounts"]}
        host["Binds"] = [*binds, *(f"{volume['Name']}:{path}:nocopy" for path, volume in volumes.items()
                                    if path not in taken)]
        self.save(creating=True)
        created = docker("POST", f"/v{version}/containers/create", {**config, "Image": old["Image"], "HostConfig": host},
                         timeout=FILES_TIMEOUT, name=self.staging)
        info = inspect(created["Id"])
        b = layer_of(info)
        self.save(b=b)
        if info["HostConfig"]["Runtime"] != old["HostConfig"]["Runtime"]:
            raise Refused("other_runtime", info["HostConfig"]["Runtime"])
        if os.stat(a["dir"]).st_dev != os.stat(b["dir"]).st_dev:
            raise Refused("other_filesystem")
        if a["image_layers"] != b["image_layers"]:
            raise Refused("other_image_layers")
        if any(len(a.get(k, "")) != len(b.get(k, "")) for k in ("link", "lower")):
            raise Refused("layer_format")
        return {"container": b["id"]}

    def holder(self):
        """'a' or 'b': whose path has the renter's directory. None: neither."""
        for side in ("a", "b"):
            layer = self.journal[side]
            try:
                if layer and os.stat(layer["dir"]).st_ino == self.journal["a"]["ino"]:
                    return side
            except FileNotFoundError:
                pass
        return None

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

    def exchange(self):
        """The renter's directory goes to B's path, and B becomes the container with the pod's name. Safe to repeat."""
        a, b = self.journal["a"], self.journal["b"]
        wait_free(a, b)
        # Docker does not sync a new container's own files: after a power cut it would no longer know B
        root = HOST + docker("GET", "/info")["DockerRootDir"]
        for directory in (f"{root}/containers/{b['id']}", f"{root}/image/overlay2/layerdb/mounts/{b['id']}"):
            if os.path.isdir(directory):
                for name in os.listdir(directory):
                    fsync(f"{directory}/{name}")
                fsync(directory)
                fsync(os.path.dirname(directory))
        side = self.holder()
        if side is None:
            raise RuntimeError(LOST)
        if side == "a":
            swap_directories(a["dir"], b["dir"])
        self.write_links()
        rename(b["id"], self.journal["name"])

    def start(self):
        try:
            docker("POST", f"/containers/{self.journal['b']['id']}/start", timeout=FILES_TIMEOUT)
        except TimeoutError as e:
            # nothing may be undone now: the journal stays, and the next process waits for Docker and then undoes it
            raise Refused("still_starting", retry=True) from e

    def commit(self):
        """B is the pod from here on. What is left of the cleanup does not fail the recreate: the next process ends it."""
        if not self.journal or self.journal["decision"] == "DELETING":
            raise Refused("nothing_to_commit")
        if self.holder() != "b":
            raise Refused("not_exchanged")
        self.save(decision="COMMITTED")
        try:
            self._finish()
        except Exception as e:  # noqa: BLE001
            return {"left": f"{type(e).__name__}: {e}"[:300]}

    def _finish(self):
        a = self.journal["a"]
        restart_policy(self.journal["b"]["id"], self.journal["restart"])  # fails, before A goes, if Docker lost B
        if not remove(a["id"]):
            drop_layer(a)
        self.forget()

    def _replacements(self):
        label = json.dumps({"label": [f"{TOKEN_LABEL}={self.journal['token']}"]})
        found = [c["Id"] for c in docker("GET", "/containers/json", all=1, filters=label)]
        return [c for c in found if c != self.journal["a"]["id"]]

    def _remove_replacement(self):
        """B, also one whose create a killed helper left under way: dockerd holds the staging name until it is done."""
        a, b = self.journal["a"], self.journal["b"]
        deadline = time.monotonic() + FILES_TIMEOUT
        while True:
            for container in self._replacements():
                remove(container)
            if b or not self.journal["creating"] or not inspect(a["id"]):
                # shortcut: with A gone nothing tells of a create still under way; its B would be left, never started
                break
            try:
                rename(a["id"], self.staging)
                self.save(creating=False)
                break
            except DockerError as e:
                if e.status != 409 or time.monotonic() > deadline:
                    raise
            time.sleep(2)
        if b:
            drop_layer(b)

    def undo(self):
        """Any failure before the commit: A gets its files, its name and its restart policy back, also when it cannot
        start. The caller then starts the container in the answer. Safe to run again; if a step fails, nothing is removed
        and the journal stays."""
        if not self.journal:
            return {"pod": None}
        if self.journal["decision"] != "PREPARED":
            raise Refused("decided", self.journal["decision"])
        return self._put_back()

    def _put_back(self):
        a, b = self.journal["a"], self.journal["b"]
        old, new = inspect(a["id"]), b and inspect(b["id"])
        side = self.holder()
        if side is None:
            if old and not (b and not new and os.stat(a["dir"]).st_ino == b["ino"]):
                raise RuntimeError(LOST)
            return self.delete()  # somebody removed the container that had the files, and Docker the files with it
        if not old and not new:
            raise Refused("no_container_for_files", self.journal[side]["dir"])
        for container in self._replacements():
            stop(container)  # waits for a start of it that is still under way
        # a journal without the field is from before it existed: its park may have begun
        if old and running(old) and old["Name"] != "/" + self.journal["name"] and self.journal.get("parking", True):
            stop(a["id"])  # a park was cut off: its stop may be under way and would end the pod after the caller's start
        if side == "b" or not old or not running(inspect(a["id"])):
            wait_free(*filter(None, (a, b)))
            if self.journal["sysbox"]:
                repair_owners(self.journal[side])
        if not old:
            self.exchange()
            self.save(decision="COMMITTED")
            self._finish()
            return {"pod": b["id"]}
        if new:
            rename(b["id"], self.staging)
        if side == "b":
            swap_directories(a["dir"], b["dir"])
        self.write_links()
        self._remove_replacement()
        rename(a["id"], self.journal["name"])
        restart_policy(a["id"], self.journal["restart"])
        self.forget()
        return {"pod": a["id"]}

    def delete(self):
        """The pod goes, wherever its files are: no exchange, so it does not wait for Sysbox to end a stop."""
        if not self.journal:
            return {"pod": None}
        self.save(decision="DELETING")
        self._remove_replacement()
        a = self.journal["a"]
        if not remove(a["id"]):
            drop_layer(a)
        self.forget()
        return {"pod": None}

    def recover(self):
        """Finish what an earlier process left."""
        if not self.journal:
            return {"pod": None}
        if self.journal["decision"] == "DELETING":
            return self.delete()
        if self.journal["decision"] == "PREPARED" or not inspect(self.journal["b"]["id"]):
            return self._put_back()
        if self.holder() != "b":
            raise RuntimeError("committed, but the files are not at the new container; nothing was changed")
        pod = self.journal["b"]["id"]
        self._finish()
        return {"pod": pod}


def main(pod_id, wait, first, repair):
    global lock, repair_program
    repair_program = repair
    if not re.fullmatch(r"[\w.-]+", pod_id) or first not in ("recover", "delete"):
        sys.exit("bad arguments")
    lock = open(LOCKS + pod_id, "a")
    deadline = time.monotonic() + float(wait)
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic() >= deadline:
                print(json.dumps({"ok": False, "reason": "locked", "detail": "", "retry": True}), flush=True)
                return
            time.sleep(0.2)
    swap = None

    def answer(call):
        try:
            reply = {"ok": True, **(call() or {})}
        except Refused as e:
            reply = {"ok": False, "reason": e.reason, "detail": e.detail, "retry": e.retry}
        except DockerError as e:
            reply = {"ok": False, "reason": "docker", "detail": str(e)[:2000], "retry": True}
        except Exception as e:  # noqa: BLE001 - unknown state: the journal stays for the next process
            reply = {"ok": False, "reason": "error", "detail": f"{type(e).__name__}: {e}"[:500], "retry": True}
        print(json.dumps(reply), flush=True)
        return reply["ok"]

    def begin():
        nonlocal swap
        swap = LayerSwap(pod_id)
        return getattr(swap, first)()

    if not answer(begin):
        return
    for line in sys.stdin:  # ends with the caller's connection, and the lock with it
        request = json.loads(line)
        operation = request.pop("do")
        if operation not in ("prepare", "park", "create", "exchange", "start", "commit", "undo", "delete"):
            sys.exit(f"unknown operation {operation}")
        answer(lambda: getattr(swap, operation)(**request))


if __name__ == "__main__":
    main(*sys.argv[1:5])
