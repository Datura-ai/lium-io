"""Real Docker + Sysbox: the pod's mount of one model folder, made by the validator's own code."""
import asyncio, os, subprocess, sys
from types import SimpleNamespace
import docker
sys.path.insert(0, "src")
from payload_models.payloads import CachedModel, ContainerCreateRequest, CustomOptions, WorkloadKind
from services.docker_service import DockerService
from services.rental_docker_sdk import ContainerRunSpec, VolumeFolderMount, _build_host_config_kwargs

REPO = "hf-internal-testing/tiny-random-LlamaForCausalLM"
VOL = "dphn_cache_hf_tiny-0a1b2c3d"
IMG = "python:3.12-slim"
OLD = sys.argv[1] == "old"  # a dockerd before 26 ignores the folder

def sh(cmd, ok=True):
    r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    if ok and r.returncode: raise SystemExit(f"FAILED {cmd}\n{r.stdout}\n{r.stderr}")
    return r

class Local:
    async def run(self, command, *a, **k):
        r = sh(command, ok=False)
        if r.returncode: print("   host said:", (r.stderr or r.stdout).strip()[-300:])
        return SimpleNamespace(exit_status=r.returncode, stdout=r.stdout, stderr=r.stderr)

svc = DockerService.__new__(DockerService)
api = docker.from_env().api
print("docker", sh("docker version -f '{{.Server.Version}} api {{.Server.APIVersion}}'").stdout.strip(), "sdk api", api._version)

def payload(sysbox, volume=VOL, repo=REPO):
    return ContainerCreateRequest(miner_hotkey="hk", executor_id="ex", pod_id="pod", docker_image=IMG, gpu_uuids=["g"],
        workload_kind=WorkloadKind.CUSTOMER_RENTAL, is_sysbox=sysbox, cached_model=CachedModel(volume=volume, repo=repo))

def pod(name, mount, sysbox, script):
    sh(f"docker rm -f {name}", ok=False)
    spec = ContainerRunSpec(image=IMG, name=name, cached_model=mount, runtime="sysbox-runc" if sysbox else None, restart_policy=None)
    kwargs = {k: v for k, v in _build_host_config_kwargs(spec).items() if v is not None}
    c = api.create_container(IMG, ["sleep", "infinity"], name=name, host_config=api.create_host_config(**kwargs))
    api.start(c["Id"])
    r = subprocess.run(["docker", "exec", "-i", name, "sh", "-s"], input=script, capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr

sh(f"docker pull -q {IMG}; docker pull -q alpine:3.19; docker volume create {VOL}")
get = f"from huggingface_hub import snapshot_download as s; print(s('{REPO}', cache_dir='/c/worker/cache/hub'))"
sh(f"docker run --rm -v {VOL}:/c {IMG} sh -c \"pip -q install huggingface_hub && python -c \\\"{get}\\\" && echo secret > /c/token && find /c -type f -exec chmod 600 {{}} +\"")
print(sh(f"docker run --rm -v {VOL}:/c alpine:3.19 sh -c 'find /c/worker/cache/hub/models--*/blobs -type f'").stdout)
START = open(sys.argv[2]).read().replace("@REPO@", REPO)
failed = []
def check(what, good, seen=""):
    print("ok  " if good else "BAD ", what, "" if good else str(seen)[-600:]); good or failed.append(what)

for sysbox in (False, True):
    tag = "sysbox" if sysbox else "runc"
    mount = asyncio.run(svc.find_cached_model(Local(), payload(sysbox), {}))
    if OLD:
        check(f"{tag}: no mount on an old Docker", mount is None, mount); continue
    check(f"{tag}: folder found", mount == VolumeFolderMount(VOL, "/lium/model", f"worker/cache/hub/models--{REPO.replace('/', '--')}/blobs"), mount)
    if not mount: continue
    rc, out, err = pod("p1", mount, sysbox, """
ls -A /lium/model; echo --; find /lium -name token; ls /lium
cat /lium/model/* | wc -c
touch /lium/model/x && echo WROTE; rm -f /lium/model/* ; ls /lium/model | wc -l
mount -o remount,rw /lium/model && touch /lium/model/y && echo REMOUNTED
mount -o remount,bind,rw /lium/model && touch /lium/model/y && echo REMOUNTED
umount /lium/model && ls -A /lium/model && echo UMOUNTED
grep /lium/model /proc/self/mountinfo
""")
    check(f"{tag}: only the blobs, no token", "token" not in out and "worker" not in out.split("--")[0], out + err)
    check(f"{tag}: cannot write", "WROTE" not in out and "REMOUNTED" not in out, out + err)
    print(out[-700:]); print(err[-900:])
    r = sh(f"docker volume rm {VOL}", ok=False)
    check(f"{tag}: the volume cannot be removed while the pod holds it", r.returncode != 0 and "in use" in r.stderr, r)
    sh("docker restart -t 1 p1"); check(f"{tag}: files there after a restart", "0" != sh("docker exec p1 sh -c 'ls /lium/model | wc -l'").stdout.strip())
    # the start command's own lines, then Hugging Face's download
    rc, out, err = pod("p2", mount, sysbox, START + f"""
set -e; pip -q install huggingface_hub >/dev/null 2>&1
python - <<'P'
import os
from huggingface_hub import snapshot_download
p = snapshot_download('{REPO}')
for n in sorted(os.listdir(p)):
    f = os.path.realpath(os.path.join(p, n)); print(n, f, os.path.getsize(f))
P
""")
    big = [l for l in out.splitlines() if "safetensors" in l or "pytorch_model" in l or "tokenizer.model" in l]
    check(f"{tag}: the large files come from the mount", rc == 0 and big and all(" /lium/model/" in l for l in big), out + err)
    small = [l for l in out.splitlines() if l.startswith("config.json")]
    check(f"{tag}: the small ones come fresh", small and "/lium/" not in small[0], out)
    print(out[-900:])
rc, out, err = pod("p3", None, False, START + "echo started")
check("the start lines do nothing without the mount", rc == 0 and "started" in out, out + err)
check("another model: no mount", asyncio.run(svc.find_cached_model(Local(), payload(False, repo="org/other"), {})) is None)
check("no volume: no mount", asyncio.run(svc.find_cached_model(Local(), payload(False, volume="dphn_cache_hf_none"), {})) is None)
check("no volume was made", "dphn_cache_hf_none" not in sh("docker volume ls").stdout)
sh("docker rm -f p1 p2 p3", ok=False)
print("FAILED" if failed else "ALL GOOD", failed); sys.exit(bool(failed))
