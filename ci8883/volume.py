"""real pod, real helper, real S3 (moto): the pod's own volume. A backup by the code on main, then by the pull request.
usage: volume.py <encrypted|plain> <runtime>; main/ and pr/ are checkouts of the two commits"""
import json, os, subprocess, sys, threading, time, types, uuid

kind, runtime = sys.argv[1:3]
encrypted = kind == "encrypted"
POD, VOL, PODID = f"pod_{kind}", f"vol-{kind}", str(uuid.uuid4())
RESTIC = os.path.expanduser("~/restic-bin/restic")


def sh(*c, ok=True, inp=None, env=None, timeout=100):
    r = subprocess.run(c, capture_output=True, text=True, input=inp, env=env, timeout=timeout)
    if ok and r.returncode: raise SystemExit(f"{c}: {r.stdout}{r.stderr}")
    return r


GW = sh("docker", "network", "inspect", "bridge", "-f", "{{(index .IPAM.Config 0).Gateway}}").stdout.strip()
KEYS = {"AWS_ACCESS_KEY_ID": "minioadmin", "AWS_SECRET_ACCESS_KEY": "minioadmin", "RESTIC_PASSWORD": "pw"}
def pod(script, ok=True): return sh("docker", "exec", POD, "bash", "-c", script, ok=ok).stdout.strip()


# the validator's own commands (docker_service.py, _build_gocryptfs_setup_and_mount_script), without the passphrase wrapping
MOUNT = """set -e
echo secret >/run/pf
if [ ! -f /lium-cipher/gocryptfs.conf ]; then
  mkdir /lium-cipher/.lium-init; gocryptfs -q -init /lium-cipher/.lium-init -scryptn 10 -passfile /run/pf
  mv /lium-cipher/.lium-init/gocryptfs.diriv /lium-cipher/.lium-init/gocryptfs.conf /lium-cipher/; rmdir /lium-cipher/.lium-init
fi
gocryptfs -q /lium-cipher /root -passfile /run/pf -kernel_cache -o allow_other -nonempty
rm /run/pf; grep ' /root fuse.gocryptfs ' /proc/mounts"""


def start():
    where = ["--device", "/dev/fuse", "-v", f"{VOL}:/lium-cipher"] if encrypted else ["-v", f"{VOL}:/root"]
    sh("docker", "run", "-d", f"--runtime={runtime}", "--cap-add", "NET_ADMIN", "--name", POD, *where, "pod:test", "sleep", "infinity")
    if encrypted: print("mount:", pod(MOUNT), flush=True)


def op(code, action, path, snapshot=None, opid=None):
    """code: the checkout whose storage_runner.py runs"""
    spec = {"operation_id": opid or str(uuid.uuid4()), "pod_id": PODID, "action": action, "snapshot_id": snapshot, "progress_interval_seconds": 0,
            "repository": {"bucket": "bkt", "access_key_id": "minioadmin", "secret_access_key": "minioadmin", "password": "pw", "endpoint": f"http://{GW}:9000"},
            "workspace": {"mode": "encrypted_running" if encrypted else "plain_volume", "volume_name": VOL, "volume_path": "/root", "requested_path": path, "container_name": POD}}
    # root, as the executor: the runner reads the pod process's mount table
    r = sh("sudo", "env", "LIUM_STORAGE_HELPER_IMAGE=helper:test", sys.executable, f"{code}/neurons/executor/src/storage_runner.py", "--spec", "-", ok=False, inp=json.dumps(spec))
    events = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]
    result = next((e for e in reversed(events) if e.get("event") == "result"), {})
    summary = next((e["payload"] for e in reversed(events) if e.get("event") == "restic" and e["payload"].get("message_type") == "summary"), {})
    print(code, action, path, r.returncode, {k: result.get(k) for k in ("status", "result_quality", "snapshot_id")},
          {k: summary[k] for k in ("files_new", "files_changed", "files_unmodified", "data_added", "total_bytes_processed", "files_restored") if k in summary}, flush=True)
    if result.get("status") != "COMPLETED": print("   ", r.stdout[-1500:], r.stderr[-900:], flush=True)
    return types.SimpleNamespace(out=r.stdout, summary=summary, status=result.get("status"), quality=result.get("result_quality"), id=result.get("snapshot_id"))


def backup(code, path="/root"):
    b = op(code, "backup", path); assert (b.status, b.quality) == ("COMPLETED", "FULL"), b.out[-2000:]
    return b


def parent(snapshot):
    listed = json.loads(sh(RESTIC, "-r", f"s3:http://{GW}:9000/bkt/{PREFIX}", "--no-cache", "snapshots", "--json", env={**os.environ, **KEYS}).stdout)
    s = next(s for s in listed if s["id"] == snapshot); print("  host", s["hostname"], "paths", s["paths"], "parent", (s.get("parent") or "none")[:8], flush=True)
    return s.get("parent")


def listing(folder):
    return pod(f"cd {folder} && find . -path ./restored -prune -o -type f -print0 | sort -z | xargs -0 sha256sum; "
               "find . -path ./restored -prune -o -mindepth 1 -printf '%p %y %U:%G %m %l\\n' | sort")


start()
print(pod("python3 -c \"import urllib.request as u; print(u.urlopen(u.Request('http://%s:9000/bkt', method='PUT'), timeout=5).status)\"" % GW), "bucket", flush=True)
sh("docker", "exec", "-i", POD, "python3", "-", inp="""import os
for d in range(100):
    os.makedirs(f'/root/many/{d}')
    for f in range(50): open(f'/root/many/{d}/{f}', 'w').write(f'{d}-{f}')
os.makedirs('/root/my models/sub')
open('/root/my models/weights', 'wb').write(os.urandom(60_000_000))
open('/root/my models/sub/' + 'n' * 200, 'w').write('long name')
open('/root/run.sh', 'w').write('echo hi'); os.chmod('/root/run.sh', 0o750)
os.chown('/root/run.sh', 1000, 1001); os.chown('/root/my models/sub', 33, 33)
os.symlink('/etc/passwd', '/root/link'); os.symlink('run.sh', '/root/rel')
""")

print("== 1 a backup by main, then one by the pull request")
first = backup("main")
found = sh(sys.executable, "-c", f"import urllib.request as u, re; print(re.findall(r'<Key>(.*?)config</Key>', u.urlopen('http://{GW}:9000/bkt?list-type=2').read().decode())[0])").stdout.strip()
PREFIX = found.rstrip("/")
parent(first.id)
second = backup("pr")
assert parent(second.id) == first.id, "the backup of main is not the parent"
assert second.summary["files_new"] == second.summary["files_changed"] == 0 and second.summary["files_unmodified"] == first.summary["files_new"], second.summary
assert second.summary["data_added"] < 1_000_000, second.summary

print("== 1b a folder inside the volume keeps its own chain, and the pod's process ID changes")
sub = backup("pr", "/root/my models"); assert parent(sub.id) is None
sh("docker", "rm", "-f", POD); start()
pod("echo new >/root/added")
third = backup("pr")
assert parent(third.id) == second.id and third.summary["files_new"] == 1 and third.summary["files_changed"] == 0, third.summary
assert third.summary["data_added"] < 1_000_000, third.summary

print("== 2 restore into a new folder: content, owners, modes, links")
before = listing("/root")
r = op("pr", "restore", "/root/restored", third.id); assert (r.status, r.quality) == ("COMPLETED", "FULL"), r.out[-2000:]
after = listing("/root/restored")
assert before == after, "\n".join(set(before.splitlines()) ^ set(after.splitlines()))
print(len(before.splitlines()), "lines of checksums, owners, modes and links are the same", flush=True)
print(pod("ls -lan /root/restored | head; stat -c '%u:%g %a %n' /root/restored/run.sh '/root/restored/my models/sub'"))
pod("rm -rf /root/restored")
old = op("pr", "restore", "/root/restored", first.id); assert (old.status, old.quality) == ("COMPLETED", "FULL")
pod("rm -f /root/added"); assert listing("/root") == listing("/root/restored"), "the snapshot of main"
print("the snapshot made by main restores the same way", flush=True)
r = op("pr", "restore", "/root/restored", third.id); assert r.status == "FAILED" and "new or empty" in r.out


def removed_mid_backup(opid=None):
    pod("rm -rf /root/restored; head -c 2000000000 /dev/urandom >/root/big")
    done = []
    t = threading.Thread(target=lambda: done.append(op("pr", "backup", "/root", opid=opid))); t.start()
    while t.is_alive() and "lium-storage" not in sh("docker", "ps", "--format", "{{.Names}}").stdout: time.sleep(.3)
    for _ in range(60):  # until restic itself reads files
        if sh("bash", "-c", "ps -eo args | grep -q '^[r]estic .*backup'", ok=False).returncode == 0: break
        time.sleep(.2)
    time.sleep(3); assert t.is_alive(), "backup too fast"
    sh("docker", "rm", "-f", POD); gone = time.monotonic(); t.join(90); took = time.monotonic() - gone
    left = sh("docker", "ps", "--format", "{{.Names}}").stdout
    print("ended", round(took, 1), "s after the pod was gone; helpers left:", left.count("lium-storage"), flush=True)
    assert not t.is_alive() and took < 30 and "lium-storage" not in left
    return done[0]


if encrypted:
    print("== 3 the pod is removed while its backup runs")
    gone = removed_mid_backup()
    assert gone.status == "FAILED" and "the pod stopped or was removed" in gone.out or gone.quality == "PARTIAL" and gone.id, gone.out[-2000:]
    print("== 3b the same, with a snapshot of this operation already saved")
    start(); pod("rm -f /root/big"); opid = str(uuid.uuid4())
    saved = op("pr", "backup", "/root", opid=opid); assert saved.status == "COMPLETED"
    gone = removed_mid_backup(opid)
    assert (gone.status, gone.quality, gone.id) == ("COMPLETED", "PARTIAL", saved.id), gone.out[-2000:]
print("OK", kind, runtime)
