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
def setup(key, other=False):
    info = NS(name=V, iam_user_access_key=key, iam_user_secret_key="testsecret")
    return asyncio.run(DockerService._install_s3fs_plugin_instance(None, ssh_client=Local(), plugin_alias=P, plugin_image=IMG,
        volume_info=info, mount_options=OPTS, log_extra={}, cache_before=0, reuse_enabled=lambda: other))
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
print("FAILED:" if bad else "ALL PASS", bad); sys.exit(bool(bad))
