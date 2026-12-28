import os, subprocess, sys, time
sys.path.insert(0, "src")
os.environ.setdefault("VOLUME_MASTER_SECRET", "test-master-secret-32-chars-long!!")
import docker
from services.rental_docker_sdk import ContainerRunSpec, VolumeMount, _build_host_config_kwargs

V, P = "testvol", "s3fs-testvol"
IMG = "daturaai/compute-subnet-validator:s3fs-volume-plugin"
api = docker.APIClient(version="auto")
bad = []

def sh(cmd, check=False):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
    if check and r.returncode:
        raise SystemExit(f"{cmd}: {r.stdout} {r.stderr}")
    return r.returncode, (r.stdout + r.stderr).strip()

def step(name, ok, detail=""):
    print(("PASS " if ok else "FAIL "), name, "|", str(detail)[:300], flush=True)
    if not ok:
        bad.append(name)

def plugin():
    sh(f"docker plugin install {IMG} --alias {P} --grant-all-permissions --disable")
    sh(f"docker plugin set {P} AWSACCESSKEYID=testkey AWSSECRETACCESSKEY=testsecret", True)
    sh(f"docker plugin set {P} DEFAULT_S3FSOPTS=allow_other,umask=0000,url=http://127.0.0.1:9000,use_path_request_style,sigv4", True)
    sh(f"docker plugin enable {P}", True)

def volume():
    sh(f"docker volume create -d {P} {V}", True)

def run(name, cmd, driver=P):
    name = name if name.startswith("kept_") else "pod_" + name
    """our own host config; returns None or the error text"""
    spec = ContainerRunSpec(image="busybox", name=name, volumes=(VolumeMount(V, "/mnt", driver=driver),), restart_policy=None)
    try:
        c = api.create_container("busybox", ["sh", "-c", cmd], name=name, volumes=["/mnt"],
                                 host_config=api.create_host_config(**_build_host_config_kwargs(spec)))
        api.start(c["Id"])
    except docker.errors.APIError as e:
        return str(e.explanation or e)

def driver_of(name):
    return [(m["Type"], m.get("Driver"), m["Destination"]) for m in api.inspect_container("pod_" + name)["Mounts"]]

def in_bucket(f):
    return f"<Key>{f}</Key>" in sh(f"curl -s 'http://127.0.0.1:9000/{V}?list-type=2'")[1]

def drop(*names):
    for n in names:
        sh(f"docker rm -f {n if n.startswith('kept_') else 'pod_' + n}")


import asyncio
from types import SimpleNamespace as NS
from services.docker_service import DockerService

class Local:
    root = True
    async def run(self, cmd, *a, **k):
        r = subprocess.run((["sudo"] if self.root else []) + ["sh", "-c", cmd], capture_output=True, text=True, timeout=120)
        return NS(exit_status=r.returncode, stdout=r.stdout, stderr=r.stderr)

OPTS = "allow_other,umask=0000,url=http://127.0.0.1:9000,use_path_request_style,sigv4"
from services.docker_service import inflight_creates as REG
NODE = ("miner", "node")
OWN = ("pod_own", "kept_unmounted_own_")
def coro(key, other=False, ssh=None, pod="pod-a"):
    info = NS(name=V, iam_user_access_key=key, iam_user_secret_key="testsecret")
    return DockerService._install_s3fs_plugin_instance(None, ssh_client=ssh or Local(), plugin_alias=P, plugin_image=IMG,
        volume_info=info, mount_options=OPTS, log_extra={}, cache_before=0, own_names=OWN,
        reuse_enabled=lambda: other or REG.other_pod_starts_with_external_volume(pod, NODE, V),
        volume_turn=lambda: REG.external_volume_turn(NODE, V))
def setup(key, other=False):
    return asyncio.run(coro(key, other))

class Beside(Local):
    """starts a sibling pod with the Volume at the moment a given command goes out"""
    def __init__(self, at, slow): self.at, self.slow, self.task, self.log = at, slow, None, []
    async def sibling(self):
        async with REG.starts_with_external_volume("pod-b", NODE, V):
            self.log.append("sibling begins")
            while (await Local().run(f"docker plugin inspect -f '{{{{.Enabled}}}}' {P}")).stdout.strip() != "true":
                await asyncio.sleep(0.2)
            await asyncio.sleep(self.slow); volume(); self.err = await asyncio.to_thread(run, "sib", "sleep 600")
            self.log.append("sibling runs")
    async def run(self, cmd, *a, **k):
        if self.at in cmd and self.task is None:
            self.task = asyncio.create_task(self.sibling()); await asyncio.sleep(1)
        self.log.append("disable" if "plugin disable" in cmd else "cmd")
        return await Local().run(cmd, *a, **k)
async def beside(at, key, slow=0):
    ssh = Beside(at, slow); r = await coro(key, ssh=ssh); await ssh.task
    return ssh, r
def key_now():
    return sh(f"docker plugin inspect --format '{{{{index .Settings.Env 0}}}} {{{{.Enabled}}}}' {P}")[1]
def write(pod, f):
    return sh(f"docker exec pod_{pod} sh -c 'echo x > /mnt/{f} && sync'")

sh("docker pull -q busybox", True)
setup("key1"); step("first setup", key_now() == "AWSACCESSKEYID=key1 true", key_now()); volume()
e = run("a", "sleep 600"); time.sleep(3)
rc, out = write("a", "a1.txt"); time.sleep(2); step("pod a writes to the bucket", e is None and rc == 0 and in_bucket("a1.txt"), e or out)
r = setup("key2"); step("a runs: the next setup changes nothing", r == [] and key_now() == "AWSACCESSKEYID=key1 true", key_now())
rc, out = write("a", "a2.txt"); time.sleep(2); step("a still writes to the bucket", rc == 0 and in_bucket("a2.txt"), out)
sh("docker stop -t 1 pod_a", True)
step("another pod is stopped: nothing changes", setup("key2") == [] and key_now() == "AWSACCESSKEYID=key1 true", key_now())
drop("a")
step("no container, only the handle: a new setup", setup("key2") != [] and key_now() == "AWSACCESSKEYID=key2 true", key_now()); volume()
sh(f"docker create --name pod_made -v {V}:/mnt busybox sleep 600", True)
step("another pod between create and start: nothing changes", setup("key3") == [] and key_now() == "AWSACCESSKEYID=key2 true", key_now())
sh("docker start pod_made", True); time.sleep(3); rc, out = write("made", "m1.txt"); time.sleep(2)
step("that one writes to the bucket", rc == 0 and in_bucket("m1.txt"), out); drop("made")
step("another start is registered: nothing changes", setup("key3", other=True) == [] and key_now() == "AWSACCESSKEYID=key2 true", key_now())
# an ordinary reboot: the pod's old container is parked as <name>__prev, an older kept copy may lie beside it
for names in (("own__prev",), ("own__prev", "kept_unmounted_own_123")):
    for n in names:
        if n == "own__prev" and len(names) == 2: drop(n)
        e = run(n, "sleep 600"); step(f"{n} started", e is None, e); sh(f"docker stop -t 1 {n if n.startswith('kept_') else 'pod_' + n}", True)
    k = f"key4{len(names)}"
    step(f"a lone reboot beside {names} gets the new keys", setup(k) != [] and key_now() == f"AWSACCESSKEYID={k} true", key_now())
    volume(); e = run("own", "sleep 600"); time.sleep(3); f = f"n{len(names)}.txt"; rc, out = write("own", f); time.sleep(2)
    step("the rebooted pod writes to the bucket", e is None and rc == 0 and in_bucket(f), e or out); drop("own")
# a sibling begins while the driver is being disabled: it waits, then runs and writes
ssh, r = asyncio.run(beside("plugin disable", "key5")); time.sleep(3)
step("the sibling begins only after the disable", ssh.log.index("disable") < ssh.log.index("sibling begins"), ssh.log)
rc, out = write("sib", "s1.txt"); time.sleep(2)
step("that sibling writes to the bucket", ssh.err is None and rc == 0 and in_bucket("s1.txt") and key_now() == "AWSACCESSKEYID=key5 true", (ssh.err, out, key_now()))
drop("sib")
ssh, r = asyncio.run(beside("plugin inspect", "key6", slow=5)); time.sleep(3)
rc, out = write("sib", "s2.txt"); time.sleep(2)
step("a sibling that began first: no disable, and it writes", r == [] and "disable" not in ssh.log and ssh.err is None and rc == 0 and in_bucket("s2.txt") and key_now() == "AWSACCESSKEYID=key5 true", (ssh.log, ssh.err, out, key_now()))
drop("sib", "own__prev", "kept_unmounted_own_123")
# the listing is empty, then a container takes the Volume before the disable: Docker refuses
class Late(Local):
    kept = None
    async def run(self, cmd, *a, **k):
        if "plugin disable" in cmd:
            self.kept = cmd; volume(); self.err = await asyncio.to_thread(run, "late", "sleep 600")
        return await Local().run(cmd, *a, **k)
late = Late(); r = asyncio.run(coro("key7", ssh=late)); time.sleep(2)
rc, out = write("late", "l1.txt"); time.sleep(2)
step("a container that came after the listing: Docker refuses", late.err is None and len(r) == 1 and r[0].exit_status != 0 and rc == 0 and in_bucket("l1.txt") and key_now() == "AWSACCESSKEYID=key5 true", (r and r[0].stderr, late.err, out, key_now()))
drop("late")
# a forced disable that reaches the host after a later start took its turn does nothing
e = run("own__prev", "sleep 600"); sh("docker stop -t 1 pod_own__prev", True)
class Keep(Local):
    async def run(self, cmd, *a, **k):
        if "plugin disable" in cmd: self.kept = cmd; return NS(exit_status=1, stdout="", stderr="held back")
        return await Local().run(cmd, *a, **k)
keep = Keep(); asyncio.run(coro("key8", ssh=keep)); assert " -f" in keep.kept, keep.kept
e = run("sib", "sleep 600"); setup("key8"); r = asyncio.run(Local().run(keep.kept)); rc, out = write("sib", "s3.txt"); time.sleep(2)
step("a late forced disable of an earlier start does nothing", e is None and r.exit_status != 0 and rc == 0 and in_bucket("s3.txt") and key_now() == "AWSACCESSKEYID=key5 true", (e, r.stderr, out, key_now()))
drop("sib")
# a disable that still runs on the host: the next start waits for it
p = subprocess.Popen(["sudo", "flock", f"/run/lium-{P}.lock", "sleep", "6"]); time.sleep(1); t = time.monotonic()
r = setup("key9"); step("the next start waits for a disable under way", time.monotonic() - t > 4 and key_now() == "AWSACCESSKEYID=key9 true", (time.monotonic() - t, key_now())); p.wait()
# no lock on this host (not root: /proc/1/root is closed): the driver stays as it is and the pod starts
class NoLock(Local): root = False
r = asyncio.run(coro("key10", ssh=NoLock())); volume(); e = run("own", "sleep 600"); time.sleep(3); rc, out = write("own", "x1.txt"); time.sleep(2)
step("without the lock the pod starts on the driver as it is", e is None and len(r) == 1 and r[0].exit_status != 0 and rc == 0 and in_bucket("x1.txt") and key_now() == "AWSACCESSKEYID=key9 true", ([(x.exit_status, x.stderr) for x in r], e, out, key_now()))
# a sibling whose name begins like ours is not ours
drop('own', 'own__prev')
e = run("own2__prev", "sleep 600"); sh("docker stop -t 1 pod_own2__prev", True)
step("a stopped sibling with a longer name: nothing changes", e is None and setup("key11") == [] and key_now() == "AWSACCESSKEYID=key9 true", (e, key_now())); drop("own2__prev")
# our last parked copy goes before the locked read; with late=True a sibling takes the Volume right before the disable
class Gone(Local):
    def __init__(self, late): self.late = late
    async def run(self, cmd, *a, **k):
        if "plugin disable" in cmd:
            sh("docker rm pod_own__prev", True)
            if self.late:
                head, tail = cmd.rsplit("/usr/bin/docker plugin disable", 1)
                cmd = head + f"docker run -d --name pod_late --mount type=volume,src={V},dst=/mnt,volume-driver={P} busybox sleep 600 >/dev/null; /usr/bin/docker plugin disable" + tail
        return await Local().run(cmd, *a, **k)
volume()
for late, key in ((True, "key12"), (False, "key13")):
    e = run("own__prev", "sleep 600"); sh("docker stop -t 1 pod_own__prev", True)
    r = asyncio.run(coro(key, ssh=Gone(late))); time.sleep(2)
    if late:
        rc, out = write("late", "g1.txt"); time.sleep(2)
        step("our copy is gone and a sibling takes the Volume: Docker refuses, it writes", e is None and len(r) == 1 and r[0].exit_status != 0 and rc == 0 and in_bucket("g1.txt") and key_now() == "AWSACCESSKEYID=key9 true", (e, r and r[0].stderr, out, key_now())); drop("late", "own__prev"); volume()
    else:
        volume(); e = run("own", "sleep 600"); time.sleep(3); rc, out = write("own", "g2.txt"); time.sleep(2)
        step("our copy is gone and nobody takes it: new keys, the pod writes", e is None and r != [] and rc == 0 and in_bucket("g2.txt") and key_now() == "AWSACCESSKEYID=key13 true", (e, out, key_now())); drop("own")
# Docker's volume manager knows a sibling that ps does not list yet
class Hidden(Local):
    async def run(self, cmd, *a, **k):
        if "plugin disable" in cmd:
            self.err = await asyncio.to_thread(run, "hid", "sleep 600")
            assert "--no-trunc" in cmd, cmd
            cmd = cmd.replace("--no-trunc", "--filter name=pod_own__prev --no-trunc")
        r = await Local().run(cmd, *a, **k)
        return r
drop('own', 'own__prev'); volume(); e = run("own__prev", "sleep 600"); sh("docker stop -t 1 pod_own__prev", True)
hid = Hidden(); r = asyncio.run(coro("key14", ssh=hid)); time.sleep(2); rc, out = write("hid", "h1.txt"); time.sleep(2)
step("a sibling only Docker's volume list knows: no disable, it writes", e is None and hid.err is None and len(r) == 1 and r[0].exit_status != 0 and rc == 0 and in_bucket("h1.txt") and key_now() == "AWSACCESSKEYID=key13 true", (e, hid.err, r and (r[0].exit_status, r[0].stderr), out, key_now()))
print("Docker says:", sh(f"docker volume rm {V}")[1][:200]); drop("hid", "own__prev")
print("FAILED:" if bad else "ALL PASS", bad); sys.exit(bool(bad))
