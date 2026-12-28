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
    name = "pod_" + name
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
        sh(f"docker rm -f pod_{n}")


import asyncio
from types import SimpleNamespace as NS
from services.docker_service import DockerService

class Local:
    async def run(self, cmd, *a, **k):
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=120)
        return NS(exit_status=r.returncode, stdout=r.stdout, stderr=r.stderr)

OPTS = "allow_other,umask=0000,url=http://127.0.0.1:9000,use_path_request_style,sigv4"
from services.docker_service import inflight_creates as REG
NODE = ("miner", "node")
def coro(key, other=False, ssh=None, pod="pod-a"):
    info = NS(name=V, iam_user_access_key=key, iam_user_secret_key="testsecret")
    return DockerService._install_s3fs_plugin_instance(None, ssh_client=ssh or Local(), plugin_alias=P, plugin_image=IMG,
        volume_info=info, mount_options=OPTS, log_extra={}, cache_before=0,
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
r = setup("key2"); step("a runs: the next setup changes nothing", [x.exit_status for x in r] == [1] and key_now() == "AWSACCESSKEYID=key1 true", key_now())
rc, out = write("a", "a2.txt"); time.sleep(2); step("a still writes to the bucket", rc == 0 and in_bucket("a2.txt"), out)
sh("docker stop -t 1 pod_a", True)
rc, out = sh(f"docker plugin disable {P}"); step("a is stopped: without -f Docker refuses", rc != 0 and key_now() == "AWSACCESSKEYID=key1 true", out)
step("a is stopped: a new setup", setup("key2") != [] and key_now() == "AWSACCESSKEYID=key2 true", key_now())
volume(); e = run("b", "sleep 600"); time.sleep(3)
rc, out = write("b", "b1.txt"); time.sleep(2); step("its replacement writes to the bucket", e is None and rc == 0 and in_bucket("b1.txt"), e or out)
drop("b"); rc, out = sh("docker start pod_a"); time.sleep(3)
rc2, out2 = write("a", "a3.txt"); time.sleep(2); step("the stopped pod starts again and writes to the bucket", rc == 0 and rc2 == 0 and in_bucket("a3.txt"), out + out2)
drop("a"); sh(f"docker volume rm {V}", True); volume()
step("another start has the volume, no container yet: nothing changes", setup("key3", other=True) == [] and key_now() == "AWSACCESSKEYID=key2 true", key_now())
e = run("c", "sleep 600"); time.sleep(3); rc, out = write("c", "c1.txt"); time.sleep(2)
step("that start writes to the bucket", e is None and rc == 0 and in_bucket("c1.txt"), e or out)
drop("c"); sh(f"docker volume rm {V}", True); volume()
# a lone pod: its own stopped container and an older kept copy of it hold the Volume
for n in ("kept", "parked"):
    e = run(n, "sleep 600"); step(f"{n} started", e is None, e); sh(f"docker stop -t 1 pod_{n}", True)
step("a lone reboot beside a kept copy gets the new keys", setup("key4") != [] and key_now() == "AWSACCESSKEYID=key4 true", key_now())
volume(); e = run("new", "sleep 600"); time.sleep(3); rc, out = write("new", "n1.txt"); time.sleep(2)
step("the rebooted pod writes to the bucket", e is None and rc == 0 and in_bucket("n1.txt"), e or out)
drop("new", "kept"); 
# a sibling begins while the driver is being disabled: it waits, then runs and writes
ssh, r = asyncio.run(beside("plugin disable", "key5")); time.sleep(3)
step("the sibling begins only after the disable", ssh.log.index("disable") < ssh.log.index("sibling begins"), ssh.log)
rc, out = write("sib", "s1.txt"); time.sleep(2)
step("that sibling writes to the bucket", ssh.err is None and rc == 0 and in_bucket("s1.txt") and key_now() == "AWSACCESSKEYID=key5 true", (ssh.err, out, key_now()))
drop("sib")
# a sibling began before the disable: the driver stays as it is
ssh, r = asyncio.run(beside("plugin inspect", "key6", slow=5)); time.sleep(3)
step("a sibling that began first: no disable", r == [] and "disable" not in ssh.log and key_now() == "AWSACCESSKEYID=key5 true", (ssh.log, key_now()))
rc, out = write("sib", "s2.txt"); time.sleep(2)
step("that sibling writes too", ssh.err is None and rc == 0 and in_bucket("s2.txt"), (ssh.err, out))
drop("sib")
# it runs already when the setup asks the host: the host leaves the driver alone
ssh, r = asyncio.run(beside("plugin inspect", "key7")); time.sleep(3)
rc, out = write("sib", "s4.txt"); time.sleep(2)
step("a sibling that runs by then: the host leaves the driver alone", [x.exit_status for x in r] == [1] and rc == 0 and in_bucket("s4.txt") and key_now() == "AWSACCESSKEYID=key5 true", (ssh.log, key_now(), out))
# the disable reaches the host late, when the sibling already runs: the host itself ends it
r = asyncio.run(Local().run(f"pods=$(/usr/bin/docker ps -q --filter volume={V}) && [ -z \"$pods\" ] && /usr/bin/docker plugin disable {P} -f"))
rc, out = write("sib", "s3.txt"); time.sleep(2)
step("a late disable leaves the running sibling alone", r.exit_status != 0 and rc == 0 and in_bucket("s3.txt"), out)
print("FAILED:" if bad else "ALL PASS", bad); sys.exit(bool(bad))
