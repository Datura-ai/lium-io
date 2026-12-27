"""Real Docker + Sysbox: the pod's mounts of one model's weights files, made by the validator's own code."""
import asyncio, subprocess, sys
from types import SimpleNamespace
import docker
sys.path.insert(0, "src")
from payload_models.payloads import CachedModel, ContainerCreateRequest, WorkloadKind
from services.docker_service import DockerService
from services.rental_docker_sdk import ContainerRunSpec, _build_host_config_kwargs

REPO = "hf-internal-testing/tiny-random-LlamaForCausalLM"
SIZE = "4131280"
VOLS = {
    "blobs": "dphn_cache_hf_blobs-0a1b2c3d",
    "shared": "dphn_cache_hf_shared-0a1b2c3d",
    "snapshot": "dphn_cache_hf_snap-0a1b2c3d",
}
IMG = "python:3.12-slim"
OLD = sys.argv[1] == "old"  # a dockerd before 26 ignores the file


def sh(cmd, ok=True):
    r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    if ok and r.returncode:
        raise SystemExit(f"FAILED {cmd}\n{r.stdout}\n{r.stderr}")
    return r


class Local:
    async def run(self, command, *a, **k):
        r = sh(command, ok=False)
        if r.returncode:
            print("   host said:", (r.stderr or r.stdout).strip()[-300:])
        return SimpleNamespace(exit_status=r.returncode, stdout=r.stdout, stderr=r.stderr)


svc = DockerService.__new__(DockerService)
api = docker.from_env().api
print("docker", sh("docker version -f '{{.Server.Version}} api {{.Server.APIVersion}}'").stdout.strip(), "sdk api", api._version)


def find(sysbox, volume, repo=REPO):
    payload = ContainerCreateRequest(
        miner_hotkey="hk", executor_id="ex", pod_id="pod", docker_image=IMG, gpu_uuids=["g"],
        workload_kind=WorkloadKind.CUSTOMER_RENTAL, is_sysbox=sysbox, cached_model=CachedModel(volume=volume, repo=repo),
    )
    return asyncio.run(svc.find_cached_model(Local(), payload, {}))


def pod(name, files, sysbox, script, image=IMG):
    sh(f"docker rm -f {name}", ok=False)
    spec = ContainerRunSpec(
        image=image, name=name, cached_model=files, runtime="sysbox-runc" if sysbox else None, restart_policy=None
    )
    kwargs = {k: v for k, v in _build_host_config_kwargs(spec).items() if v is not None}
    c = api.create_container(image, ["sleep", "infinity"], name=name, host_config=api.create_host_config(**kwargs))
    api.start(c["Id"])
    r = subprocess.run(["docker", "exec", "-i", name, "bash", "-s"], input=script, capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


failed = []


def check(what, good, seen=""):
    print("ok  " if good else "BAD ", what, "" if good else str(seen)[-900:])
    good or failed.append(what)


sh(f"docker pull -q {IMG}; docker pull -q alpine:3.19")
HUB = "/c/worker/cache/hub"
FOLDER = f"{HUB}/models--{REPO.replace('/', '--')}"
for layout, vol in VOLS.items():
    version = "2.8.0" if layout == "shared" else "1.29.0"
    # the third way: a downloader that writes the file into the snapshot itself
    after = (
        f"for f in {FOLDER}/snapshots/*/*.safetensors; do cp --remove-destination $(readlink -f $f) $f; done; rm -rf {FOLDER}/blobs"
        if layout == "snapshot" else "true"
    )
    sh(f"docker volume create {vol}")
    p = subprocess.run(
        ["docker", "run", "--rm", "-i", "-v", f"{vol}:/c", IMG, "bash", "-es"], text=True, capture_output=True,
        input=f"""
pip -q install huggingface_hub=={version} 2>/dev/null
python -c "from huggingface_hub import snapshot_download as s; s('{REPO}', cache_dir='{HUB}')"
{after}
echo secret > /c/token; mkdir -p {HUB}/models--org--private/blobs; echo secret > {HUB}/models--org--private/blobs/{'d' * 64}
find /c -type f -exec chmod 600 {{}} +
ls -l {FOLDER}/snapshots/*/*.safetensors
""")
    print(layout, version, p.returncode, p.stdout.strip(), p.stderr[-400:] if p.returncode else "")

START = open(sys.argv[2]).read().replace("@REPO@", REPO)
GET = f"""
set -e; pip -q install huggingface_hub >/dev/null 2>&1
python -c "
import os
from huggingface_hub import snapshot_download
p = snapshot_download('{REPO}')
for n in sorted(os.listdir(p)):
    f = os.path.realpath(os.path.join(p, n)); print(n, f, os.path.getsize(f))
"
"""


def line(out, name):
    return next((l for l in out.splitlines() if l.startswith(name + " ")), "")


for sysbox in (False, True):
    for layout, vol in VOLS.items():
        tag = f"{'sysbox' if sysbox else 'runc'} {layout}"
        files = find(sysbox, vol)
        if OLD:
            check(f"{tag}: no mount on an old Docker", files == (), files)
            continue
        where = "/lium/model/snapshots/" if layout == "snapshot" else "/lium/model/blobs/"
        check(f"{tag}: one file found", len(files) == 1 and files[0].target.startswith(where), files)
        if not files:
            continue
        f = files[0].target
        print("    ", f, "<-", files[0].subpath)
        rc, out, err = pod("p1", files, sysbox, f"""
find /lium -type f; echo --
echo x >> {f} && echo WROTE; rm -f {f} && echo REMOVED; mv {f} /tmp/y && echo MOVED
apt-get -qq install -y mount >/dev/null 2>&1
mount -o remount,rw {f} && echo x >> {f} && echo REMOUNTED
mount -o remount,bind,rw {f} && echo x >> {f} && echo REMOUNTED
umount {f} && [ ! -s {f} ] && echo UMOUNTED
true""")
        check(f"{tag}: the pod sees that one file", out.split("--\n")[0].split() == [f], out + err)
        check(f"{tag}: cannot change it", not any(w in out for w in ("WROTE", "REMOVED", "MOVED", "REMOUNTED")), out + err)
        if "UMOUNTED" in out:
            print("     root in the pod can unmount it and finds an empty file")
        r = sh(f"docker volume rm {vol}", ok=False)
        check(f"{tag}: the volume cannot be removed while the pod holds it", r.returncode != 0 and "in use" in r.stderr, r)
        sh("docker restart -t 1 p1")
        check(f"{tag}: there after a restart", sh(f"docker exec p1 stat -c %s {f}").stdout.strip() == SIZE)
        # the start command's own lines, twice as after a restart, then Hugging Face's download
        rc, out, err = pod("p2", files, sysbox, START + START + GET)
        check(f"{tag}: the weights come from the mount", rc == 0 and line(out, "model.safetensors").endswith(f" {f} {SIZE}"), out + err)
        check(f"{tag}: the small files come fresh", "/root/" in line(out, "config.json"), out)
        # moved: the pod's own files without the mounts, Docker's empty mount points included
        sh("docker rm -f p3", ok=False)
        sh("docker commit p2 moved")
        rc, out, err = pod("p3", (), sysbox, f"stat -c 'left %s' {f}\n" + START + GET, image="moved")
        got = line(out, "model.safetensors")
        check(f"{tag}: after a move the weights are downloaded", rc == 0 and "left 0" in out and "/root/" in got and got.endswith(f" {SIZE}"), out + err)
rc, out, err = pod("p3", (), False, START + "echo started")
check("the start lines do nothing without the mount", rc == 0 and "started" in out, out + err)
check("another model: no mount", find(False, VOLS["blobs"], "org/other") == ())
check("no volume: no mount", find(False, "dphn_cache_hf_none") == ())
check("no volume was made", "dphn_cache_hf_none" not in sh("docker volume ls").stdout)
print("FAILED" if failed else "ALL GOOD", failed)
sys.exit(bool(failed))
