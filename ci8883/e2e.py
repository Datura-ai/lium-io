"""real pod, real helper, real S3 (minio): folders outside the volume"""
import json, subprocess, sys, uuid
runtime = sys.argv[1]
import os, signal, tempfile, types
def sh(*c, ok=True, inp=None):
    o, e = tempfile.TemporaryFile("w+"), tempfile.TemporaryFile("w+")
    p = subprocess.Popen(c, stdout=o, stderr=e, stdin=subprocess.PIPE, text=True, start_new_session=True)
    if inp: p.stdin.write(inp)
    p.stdin.close()
    try: p.wait(60)
    except subprocess.TimeoutExpired:
        o.seek(0); e.seek(0)
        print("TIMEOUT", c[:6], o.read()[-3000:], e.read()[-2000:], flush=True)
        subprocess.run(["bash", "-c", r"""docker ps -a; for h in $(docker ps -aq); do echo == $h; timeout 5 docker logs --tail 15 $h 2>&1 | cut -c1-900; done
ps -eo pid,ppid,stat,wchan:25,etime,args | grep -E 'restic|python|storage' | grep -v grep | cut -c1-400
for p in $(pgrep -x restic; pgrep -f 'restic '); do echo "-- $p"; sudo readlink /proc/$p/ns/net /proc/$p/ns/mnt /proc/$p/exe; sudo grep -E 'Cap|State|Uid' /proc/$p/status; sudo ls -l /proc/$p/fd | tail -12; sudo cat /proc/$p/net/tcp | head; done
for p in $(pgrep -x restic); do sudo timeout 25 strace -f -s 300 -e trace=network,write,openat,nanosleep -p $p 2>&1 | grep -v EAGAIN | tail -60; done
tail -15 /tmp/moto.log"""], timeout=120)
        os.killpg(p.pid, signal.SIGKILL); os._exit(1)
    o.seek(0); e.seek(0); r = types.SimpleNamespace(returncode=p.returncode, stdout=o.read(), stderr=e.read())
    if ok and r.returncode: raise SystemExit(f"{c}: {r.stdout}{r.stderr}")
    return r
GW=subprocess.run(["docker","network","inspect","bridge","-f","{{(index .IPAM.Config 0).Gateway}}"],capture_output=True,text=True).stdout.strip()
def pod(script, ok=True): return sh("docker","exec",POD,"bash","-c",script.replace("GATEWAY",GW),ok=ok).stdout.strip()
POD=f"pod_{runtime}"; PODID=str(uuid.uuid4())
sh("docker","run","-d",f"--runtime={runtime}","--name",POD,"-v",f"vol-{runtime}:/root","--tmpfs","/small:size=2m","--tmpfs","/fits:size=64m","python:3.11-slim","sleep","infinity")
pod("mkdir -p /data/sub '/opt/my models' && echo hello >/data/a && head -c 3000000 /dev/urandom >/data/sub/b && ln -s /etc/passwd /data/link && echo w >'/opt/my models/w' && echo vol >/root/invol; chown 1000:1000 /data/a; ln -s /data /dlink; mknod /data/dev b 8 0 || true")
print("pod reaches storage:", pod("python3 -c \"import urllib.request as u; print(u.urlopen('http://GATEWAY:9000/moto-api/', timeout=5).status)\" 2>&1 | tail -1", ok=False), flush=True)
H=["docker","run","--rm","-e","AWS_ACCESS_KEY_ID=minioadmin","-e","AWS_SECRET_ACCESS_KEY=minioadmin","-e","RESTIC_PASSWORD=pw","--entrypoint","timeout",f"--network=container:{POD}","helper:test","20","restic","-r",f"s3:http://{GW}:9000/bkt/x","--no-cache","-vv","snapshots","--json"]
print("bucket", pod("python3 -c \"import urllib.request as u; print(u.urlopen(u.Request('http://GATEWAY:9000/bkt', method='PUT'), timeout=5).status)\" 2>&1 | tail -1", ok=False), flush=True)
r=sh(*H,ok=False); print("plain restic", r.returncode, r.stdout[-1500:], r.stderr[-1500:], flush=True)
def op(action, path, snapshot=None, opid=None):
    spec={"operation_id":opid or str(uuid.uuid4()),"pod_id":PODID,"action":action,"snapshot_id":snapshot,"progress_interval_seconds":0,
     "repository":{"bucket":"bkt","access_key_id":"minioadmin","secret_access_key":"minioadmin","password":"pw","endpoint":f"http://{GW}:9000"},
     "workspace":{"mode":"container","volume_name":f"vol-{runtime}","volume_path":"/root","requested_path":path,"container_name":POD}}
    r=sh(sys.executable,"neurons/executor/src/storage_runner.py","--spec","-",ok=False,inp=json.dumps(spec))
    ev=[json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]
    res=next((e for e in reversed(ev) if e.get("event")=="result"),{})
    summ=next((e["payload"] for e in reversed(ev) if e.get("event")=="restic" and e["payload"].get("message_type")=="summary"),{})
    print(action,path,r.returncode,json.dumps(res)[:300],{k:summ.get(k) for k in("files_new","files_unmodified","total_bytes_processed","files_restored")},flush=True)
    if res.get("status")!="COMPLETED": print("   ",r.stdout[-900:],r.stderr[-900:],flush=True)
    return res,summ,r.stdout
before=pod("cd /data && find . -type f | sort | xargs sha256sum; stat -c '%u %g' a; readlink link")
b,_,_=op("backup","/data"); assert b["status"]=="COMPLETED" and b["result_quality"]=="FULL",b
root,rs,_=op("backup","/"); assert root["status"]=="COMPLETED",root
b2,s2,_=op("backup","/data"); assert s2["files_new"]==0,s2
r,_,out=op("restore","/data",b["snapshot_id"]); assert r.get("status")!="COMPLETED" and "new or empty" in out
# DAH-8883: the target's own disk decides, not the pod's main disk
r,_,out=op("restore","/small/new",b["snapshot_id"]); assert r.get("status")!="COMPLETED" and "this backup needs" in out and "GB free" in out,out[-1500:]
assert pod("ls -A /small")=="", "something was written"
r,_,_=op("restore","/fits/new",b["snapshot_id"]); assert r["status"]=="COMPLETED",r
assert pod("sha256sum </fits/new/sub/b")==pod("sha256sum </data/sub/b")
r,_,out=op("backup","/dlink"); assert "symlink" in out
r,_,out=op("backup","/proc"); assert "system folder" in out
r,_,out=op("restore","/sys/x",b["snapshot_id"]); assert r.get("status")!="COMPLETED" and "system folder" in out
sh("docker","exec","-i",POD,"python3","-",inp="import os\nfor d in range(400):\n    os.makedirs(f'/many/{d}')\n    for f in range(50): open(f'/many/{d}/{f}','w').write(f'{d}-{f}')\n")
many="cd /many && find . -type f | sort | xargs cat | sha256sum; find /many -type f | wc -l"
count=pod(many); print("many",count,flush=True)
m,ms,_=op("backup","/many"); assert m["status"]=="COMPLETED" and ms["files_new"]==20000,ms
m2,ms2,_=op("backup","/many"); assert ms2["files_new"]==0 and ms2["files_unmodified"]==20000,ms2
pod("rm -rf /many")
r,_,_=op("restore","/many",m2["snapshot_id"]); assert r["status"]=="COMPLETED",r
assert pod(many)==count
r,_,_=op("backup","/missing"); assert r.get("result_quality")=="EMPTY",r
pod("rm -rf /data")
r,_,_=op("restore","/data",b["snapshot_id"]); assert r["status"]=="COMPLETED",r
after=pod("cd /data && find . -type f | sort | xargs sha256sum; stat -c '%u %g' a; readlink link")
assert before==after,(before,after)
r,_,_=op("restore","/new/place",root["snapshot_id"]); print(r)
print(pod("ls -la /new/place /new/place/root /new/place/proc | head -60; cat '/new/place/opt/my models/w'",ok=False))
assert pod("cat '/new/place/opt/my models/w'")=="w"
assert pod("ls -A /new/place/root /new/place/proc 2>/dev/null | grep -v : | tr -d '\n'",ok=False)=="", "volume or proc in it"
# the check itself, with real IDs: the cgroup line as the helper reads it, then the launcher with the right and a wrong ID
sh("docker","run","-d","--name","other","python:3.11-slim","sleep","infinity")
pid,cid=sh("docker","inspect","-f","{{.State.Pid}} {{.Id}}",POD).stdout.split()
other=sh("docker","inspect","-f","{{.Id}}","other").stdout.strip()
HELPER=["docker","run","--rm","-i","--pid=host","--privileged","-v","/etc/ssl/certs/ca-certificates.crt:/ca.crt:ro"]
line=sh(*HELPER,"--entrypoint","cat","helper:test",f"/proc/{pid}/cgroup").stdout.strip()
print("container id",cid); print("cgroup line",line); print("cgroup version",sh("docker","info","-f","{{.CgroupVersion}} {{.CgroupDriver}}").stdout.strip())
assert cid in line and other not in line
SRC=open("neurons/executor/src/storage/rental_exec.py").read()
def launch(container): return sh(*HELPER,"--entrypoint","/usr/bin/python3","helper:test","-I","-S","-c",SRC,pid,container,"/","","/usr/local/bin/restic","/ca.crt","version",ok=False)
right,wrong=launch(cid),launch(other)
print("right id",right.returncode,right.stdout,right.stderr); print("wrong id",wrong.returncode,wrong.stdout,wrong.stderr)
assert right.returncode==0 and right.stdout.startswith("restic "),right
assert wrong.returncode!=0 and "is not in the rental's container" in wrong.stderr and not wrong.stdout,wrong
# the pod is removed while its backup is still uploading: the helper ends soon and says why
import threading, time
def removed_mid_backup(opid):
    pod("head -c 2500000000 /dev/urandom >/big")
    done={}
    t=threading.Thread(target=lambda: done.update(r=op("backup","/",opid=opid)))
    t.start()
    while t.is_alive() and "lium-storage" not in sh("docker","ps","--format","{{.Names}}").stdout: time.sleep(.5)
    time.sleep(4); assert t.is_alive(), "backup too fast"
    print("restic runs", sh("bash","-c","ps -eo etime,args | grep '[r]estic.* backup' | cut -c1-60 | head -3",ok=False).stdout)
    print("helpers before", sh("docker","ps","--format","{{.Names}} {{.Status}}").stdout, flush=True)
    sh("docker","rm","-f",POD); gone=time.monotonic(); t.join(50); took=time.monotonic()-gone
    print("ended after", round(took,1), "s", flush=True)
    assert not t.is_alive() and took<20
    left=sh("docker","ps","--format","{{.Names}}").stdout; print("running containers left:",left); assert "lium-storage" not in left
    return done["r"]
res,_,out=removed_mid_backup(None)
assert res.get("status")=="FAILED" and "the pod stopped or was removed" in out,(res,out)
assert '"event":"rerun"' in out,"restic's own shutdown error would be shown"
# the operation has saved a snapshot already when the pod goes, but its ID was never printed: found by the tag
sh("docker","run","-d",f"--runtime={runtime}","--name",POD,"-v",f"vol-{runtime}:/root","python:3.11-slim","sleep","infinity")
pod("mkdir /data; for i in 1 2 3; do echo $i >/data/$i; done")
opid=str(uuid.uuid4())
first,_,_=op("backup","/data",opid=opid); assert first["status"]=="COMPLETED",first
sh("bash","-c",f"docker ps -aq --filter name={opid} | xargs -r docker rm -f")
res,summ,out=removed_mid_backup(opid)
assert (res.get("status"),res.get("result_quality"),res.get("snapshot_id"))==("COMPLETED","PARTIAL",first["snapshot_id"]),(res,out[-1500:])
assert summ["total_files_processed"]==3,summ
print("OK",runtime)
