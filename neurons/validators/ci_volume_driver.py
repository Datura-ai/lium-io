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

print(sh("docker version --format '{{.Server.Version}}'")[1])
sh("docker pull -q busybox", True)
plugin(); volume()

e = run("a", "echo hi > /mnt/a.txt; sync; sleep 600"); time.sleep(4)
step("normal start", e is None, e or driver_of("a"))
step("its file is in the bucket", in_bucket("a.txt"))
rc, out = sh(f"docker volume rm {V}"); step("volume rm refused while the pod exists", rc != 0, out)
rc, out = sh(f"docker plugin disable {P}"); step("plugin disable without -f refused while the volume exists", rc != 0, out)
drop("a")

sh(f"docker volume rm {V}", True)
e = run("b", "echo hi > /mnt/b.txt; sync; sleep 600"); time.sleep(4)
step("volume removed after its setup: Docker makes it on S3 again", e is None and "s3fs" in str(driver_of("b")), e or driver_of("b"))
step("its file is in the bucket", in_bucket("b.txt"))
drop("b"); sh(f"docker volume rm {V}", True)

e = run("old", "echo hi > /mnt/old.txt; sleep 600", driver=None); time.sleep(2)
step("control, named without the driver: a local volume", e is None and "local" in str(driver_of("old")), e or driver_of("old"))
step("control: its file is not in the bucket", not in_bucket("old.txt"))
drop("old")
e = run("c", "sleep 600"); step("a local volume of that name: the create fails", e is not None and not sh("docker ps -q --filter name=^pod_c$")[1], e)
drop("c"); sh(f"docker volume rm {V}", True)

rc, out = sh(f"docker plugin disable {P}"); step("plugin disable without -f works once the volume is gone", rc == 0, out)
e = run("d", "sleep 600"); step("plugin off: the create fails", e is not None, e); drop("d")
rc, out = sh(f"docker plugin rm {P}"); step("plugin rm", rc == 0, out)
e = run("e", "sleep 600"); step("plugin gone: the create fails", e is not None, e); drop("e")

plugin(); volume()
e = run("f", "sleep 600"); time.sleep(2)
step("start again after a new setup", e is None, e or driver_of("f"))
sh(f"docker plugin disable {P} -f")
rc, out = sh("docker exec pod_f sh -c 'echo x > /mnt/late.txt'")
step("forced plugin disable under a running pod: writes fail, nothing local", rc != 0, out)
drop("f")
# the edit path: enabled again with its volume kept, does an unforced disable still work after the volume is gone?
sh(f"docker plugin enable {P}"); print(sh(f"docker volume rm {V}"))
rc, out = sh(f"docker plugin disable {P}"); print("after force-disable, enable, volume rm: unforced disable rc", rc, out)
print("FAILED:" if bad else "ALL PASS", bad); sys.exit(bool(bad))
