import asyncio
import json
import re
import shlex
from dataclasses import dataclass

import asyncssh

from services.const import DOCKER_DIND_IMAGE, DOCKER_DIND_IMAGE_AARCH64, LIUM_POD_ID_LABEL

# Bounded so a crash-looping worker can't flood the log line; keep the tail,
# not the head — a dying entrypoint prints its fatal error last.
_CONTAINER_DEATH_LOG_TAIL_LINES = 100
_CONTAINER_DEATH_LOG_MAX_CHARS = 4000

# dockerd's two bind refusals name the host address the bind was for:
#   `failed to bind host port for 0.0.0.0:9101:192.0.2.2:22/tcp: address already in use`
#   `failed to bind host port 0.0.0.0:9030/tcp: address already in use`
#   `Bind for 0.0.0.0:9101 failed: port is already allocated`
_BOUND_HOST_PORT_RE = re.compile(
    r"(?:Bind for|failed to bind host port(?: for)?) (?:\[[0-9a-fA-F:.]{0,45}\]|[0-9.]{1,15}):(\d{1,5})(?![0-9])"
)


def bound_host_port(text: str) -> int | None:
    """The host port dockerd could not bind, read from its refusal text; None when the text has none."""
    match = _BOUND_HOST_PORT_RE.search(text)
    if match is None:
        return None
    port = int(match.group(1))
    return port if 0 < port <= 65535 else None


# DAH-9149: true on the host when $p, the main process Docker names for a container, has exited: it is gone, or every
# thread of it reads as a zombie. It has no mounts any more, yet Docker can go on calling the container running. A failed
# read says nothing, and neither does a host whose processes we cannot see.
MAIN_PROCESS_EXITED = (
    "pgrep -x dockerd >/dev/null && { [ ! -e /proc/$p ] || { s=$(cat /proc/$p/task/[0-9]*/status) && "
    "printf '%s\\n' \"$s\" | awk '/^State:/ {n++; if ($2 !~ /^[ZX]$/) live=1} END {exit !n || live}'; }; }"
)

# the host's CPU picks the DinD image when the command runs there (DAH-5863); shell text, so never quote it
DIND_IMAGE_FOR_HOST_CPU = (
    f'"$([ "$(uname -m)" = aarch64 ] && echo {DOCKER_DIND_IMAGE_AARCH64} || echo {DOCKER_DIND_IMAGE})"'
)

# $1: a container's full id (64 hex, checked by the caller). Kills every process of the cgroup docker itself places
# that container in: system.slice/docker-<id>.scope (systemd driver) or docker/<id> (cgroupfs driver), the same two
# paths remove_stale_container_cgroup uses, in the v2 tree and in the v1 freezer tree. A cgroup is never looked up by
# name: a name says nothing about who owns it. cgroup.kill where the kernel has it (v2, 5.14+). No pid read from a
# cgroup is ever signalled: the pod can thaw its own cgroup or move a task out, so a listed pid may name another's
# process by the time a signal lands. Without cgroup.kill the init's SIGKILL (the caller's, before this runs) has the
# kernel kill every task of the pod's pid namespace, nested ones included; `th` thaws the cgroup and every sub-cgroup
# (one the renter froze itself included) so those kills land. `killed` only once no live (non-zombie) process is left
# in the cgroup tree; a process that outlives that reads `failed`, and the caller must not count the container as
# removed. Prints killed, none (no such cgroup: nothing left) or failed
_CGROUP_KILL_SCRIPT = (
    # th <dir> <freeze file> <thaw value>
    'th() { find "$1" -name "$2" | while read -r t; do echo "$3" > "$t"; done 2>/dev/null; }; '
    # gone <dir>: up to 3 s for every member of the tree to have exited (a zombie has; its state is Z)
    'gone() { i=0; while [ $i -lt 30 ]; do n=0; '
    'for p in $(find "$1" -name cgroup.procs -exec cat {} + 2>/dev/null); do '
    's=$(sed "s/.*) //" /proc/$p/stat 2>/dev/null | cut -d" " -f1); [ -n "$s" ] && [ "$s" != Z ] && n=1 && break; done; '
    '[ $n = 0 ] && return 0; sleep 0.1; i=$((i+1)); done; return 1; }; '
    'k=0; f=0; for d in "/sys/fs/cgroup/system.slice/docker-$1.scope" "/sys/fs/cgroup/docker/$1"; do '
    '[ -d "$d" ] || continue; '
    '{ [ -e "$d/cgroup.kill" ] && echo 1 > "$d/cgroup.kill"; } 2>/dev/null || th "$d" cgroup.freeze 0; '
    'if gone "$d"; then k=$((k+1)); else f=$((f+1)); fi; done; '
    'for d in "/sys/fs/cgroup/freezer/system.slice/docker-$1.scope" "/sys/fs/cgroup/freezer/docker/$1"; do '
    '[ -d "$d" ] || continue; th "$d" freezer.state THAWED; '
    'if gone "$d"; '
    'then k=$((k+1)); else f=$((f+1)); fi; done; '
    'if [ $f -gt 0 ]; then echo failed; elif [ $k -gt 0 ]; then echo killed; else echo none; fi'
)

# The FUSE abort's bound: the tightest caller (an edit's kill wait, _PARK_KILL_WAIT_SECONDS = 30) keeps time for the
# cgroup kill (up to 6 s per cgroup) and the init check's 3 s sleep
_FUSE_ABORT_SECONDS = 10

# $1: a container's full id. A task blocked on a FUSE mount whose daemon no longer answers sleeps uninterruptibly and
# outlives any SIGKILL, so this aborts (fusectl `abort`) each FUSE connection mounted only in mount namespaces whose
# every task belongs to the container (its thread ids from the cgroups _CGROUP_KILL_SCRIPT kills, sub-cgroups
# included). A connection any other namespace has (the host's, the executor's, another pod's) is never aborted, and
# when any other namespace's table cannot be read and confirmed, nothing is. A pod task's table counts only while its
# cgroup still names the container, and every task of a pod-only namespace is re-checked before any abort: one no longer
# in the container's cgroup aborts nothing. Prints the aborted connection ids comma-separated, or none
_FUSE_ABORT_SCRIPT = (
    'C=/sys/fs/cgroup; T=$(for r in "$C/system.slice/docker-$1.scope" "$C/docker/$1" '
    '"$C/freezer/system.slice/docker-$1.scope" "$C/freezer/docker/$1"; do [ -d "$r" ] && '
    'find "$r" \\( -name cgroup.threads -o -name tasks \\) -exec cat {} +; done 2>/dev/null); '
    '[ -n "$T" ] || { echo none; exit 0; }; '
    # one line per mount namespace: P (only the pod's tasks) or O (any other task), its inode, one member's pid and tid.
    # The scan must be whole: a task missing from it could hide another's namespace, so any stat error other than a
    # task that exited meanwhile, or a listing that did not finish, prints BAD and nothing is aborted
    'R=$( { printf "%s\\nEND\\n" "$T"; printf "%s\\n" /proc/[0-9]*/task/[0-9]*/ns/mnt '
    '| LC_ALL=C xargs -r stat -L -c "%i %n" 2>&1; echo "XR $?"; } | awk \''
    's == 0 { if ($0 == "END") s = 1; else P[$0] = 1; next } '
    '/^XR / { x = $2; next } '
    '/^[0-9]+ \\// { k = split($2, a, "/"); if (!($1 in M)) M[$1] = a[k-4] " " a[k-2]; if (!(a[k-2] in P)) O[$1] = 1; '
    'W[$1] = W[$1] " " a[k-4] "/" a[k-2]; next } '
    '/: (No such file or directory|No such process)$/ { next } { bad = 1 } '
    'END { if (bad || (x != "0" && x != "123")) { print "BAD"; exit } '
    'for (n in M) print ((n in O) ? "O" : "P"), n, M[n], W[n] }\'); '
    'case "$R" in *BAD*|"") echo none; exit 0;; esac; '
    'printf "%s\\n" "$R" | { own=; shr=; ok=1; while read -r k n p t w; do [ -n "$k" ] || continue; '
    # every task the scan put in a pod-only namespace must still be the pod's (a thread id read from its cgroup may
    # have been reused since by another's task): one that is not, and is not gone, aborts nothing at all
    'if [ "$k" = P ]; then for e in $w; do c=/proc/${e%/*}/task/${e#*/}/cgroup; '
    '[ ! -e "$c" ] || grep -qF "$1" "$c" 2>/dev/null || ok=; done; fi; '
    'f=/proc/$p/task/$t; m=$(cat "$f/mountinfo" 2>/dev/null); '
    # read through the member, then confirm it is still that namespace's (and, for the pod's, still in its cgroup)
    'if [ -z "$m" ] || [ "$(stat -L -c %i "$f/ns/mnt" 2>/dev/null)" != "$n" ] '
    '|| { [ "$k" = P ] && ! grep -qF "$1" "$f/cgroup" 2>/dev/null; }; then [ "$k" = O ] && ok=; continue; fi; '
    # the connection id is the mount's dev_t, major<<20|minor; %d so a large major never prints in exponent form
    'ids=$(printf "%s\\n" "$m" | awk \'{ for (i = 7; i <= NF; i++) if ($i == "-") { t = $(i+1); '
    'if (t == "fuse" || t == "fuseblk" || t ~ /^fuse[.]/) { split($3, d, ":"); printf "%d ", d[1] * 1048576 + d[2] } '
    'break } }\'); if [ "$k" = P ]; then own="$own $ids"; else shr="$shr $ids"; fi; done; '
    '[ -n "$ok" ] || own=; a=; for c in $own; do case " $shr ,$a" in *" $c "*|*",$c,"*) continue;; esac; '
    'x=/sys/fs/fuse/connections/$c/abort; [ -e "$x" ] && { echo 1 > "$x"; } 2>/dev/null && a="$a$c,"; done; '
    'a=${a%,}; echo "${a:-none}"; }'
)


# argv: the init's pid (empty: none), the container's full id, then the FUSE abort command. The init and its shim are
# bound to pidfds before the abort runs (up to _FUSE_ABORT_SECONDS) and signalled only through them, so a pid reused
# meanwhile is never signalled. The init counts only while its cgroup names the container, the shim only while it is a
# containerd-shim and still the live init's parent; each /proc read is trusted only if its pidfd is still live after
# it. No pidfd (kernel before 5.3) signals nothing. Prints started=, shim= and fuse= lines
_INIT_BIND_SCAN_KILL_CODE = """
import os, signal, subprocess, sys
pid, cid, scan = sys.argv[1], sys.argv[2], sys.argv[3:]

def bind(p):
    try:
        return os.pidfd_open(int(p))
    except (OSError, ValueError):
        return None

def live(fd):
    try:
        signal.pidfd_send_signal(fd, 0)
        return True
    except OSError:
        return False

def read(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return ""

def ppid(p):
    return next((line.split()[1] for line in read(f"/proc/{p}/status").splitlines() if line.startswith("PPid:")), "")

init = bind(pid) if pid else None
shim = None
started = shim_pid = ""
if init is not None:
    fields = read(f"/proc/{pid}/stat").rpartition(") ")[2].split()
    if cid in read(f"/proc/{pid}/cgroup") and len(fields) > 19 and live(init):
        started = fields[19]
        parent = ppid(pid)
        shim = bind(parent) if parent else None
        if shim is not None and not ("containerd-shim" in read(f"/proc/{parent}/cmdline") and ppid(pid) == parent
                                     and live(init) and live(shim)):
            shim = None
        shim_pid = parent if shim is not None else ""
    else:
        init = None
try:
    fuse = subprocess.run(scan, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout.strip()
except OSError:
    fuse = ""
for fd in (init, shim):
    if fd is not None:
        try:
            signal.pidfd_send_signal(fd, signal.SIGKILL)
        except OSError:
            pass
print(f"started={started}")
print(f"shim={shim_pid}")
print("fuse=" + (fuse or "none"))
"""


class DockerCommand:
    """Builds safe docker command strings."""

    @staticmethod
    def run_alpine(name: str, script: str, network_mode: str, timeout: int) -> str:
        """Build docker run command for Alpine netcat container."""
        heredoc = "__NC_EOF__"
        network_flag = f"--network={network_mode}" if network_mode == "host" else network_mode
        return (
            f"/usr/bin/docker run -d --rm --name {shlex.quote(name)} "
            f"{network_flag} docker.io/library/alpine:3.19 sh -c "
            f"'cat << \"{heredoc}\" > /tmp/nc.sh\n{script}\n{heredoc}\n"
            # `; exit $?`: as the last command sh would exec timeout, which execs the script as the
            # container's PID 1, and PID 1 ignores timeout's SIGTERM; any port nobody fetched then kept
            # the listener (and its port) up for hours. Not last, the script runs as a child and dies.
            f"timeout {timeout} sh /tmp/nc.sh; exit $?'"
        )

    @staticmethod
    def run_dind(name: str, port: int, public_key: str, sysbox: bool) -> str:
        """Build docker run command for DinD container."""
        runtime = "--runtime=sysbox-runc " if sysbox else ""
        # the inner script is one shell word, quoted once: the key never sits inside hand-made quotes
        inner = (
            f"mkdir -p ~/.ssh && echo {shlex.quote(public_key)} >> ~/.ssh/authorized_keys "
            "&& ssh-keygen -A && service ssh start && tail -f /dev/null"
        )
        return (
            f"/usr/bin/docker run -d {runtime} --name {shlex.quote(name)} "
            f"--label {shlex.quote(f'{LIUM_POD_ID_LABEL}={name}')} "
            "--gpus all "
            f"-p {int(port)}:22 {DIND_IMAGE_FOR_HOST_CPU} sh -c {shlex.quote(inner)}"
        )

    @staticmethod
    def remove_with_volumes(name: str) -> str:
        """Build docker rm command that also removes anonymous volumes."""
        return f"/usr/bin/docker rm -fv {shlex.quote(name)}"

    @staticmethod
    def dind_diagnostics(name: str, lines: int = 40) -> str:
        """What a DinD container whose sshd never answered has to say (DAH-2856).

        The image's entrypoint waits for the inner dockerd before it runs the validator's
        `service ssh start`; when that dockerd cannot start, sshd never does. supervisord in the
        image writes dockerd's stderr to /var/log/dockerd.err.log, not to the container log, so
        both are read: the container log first, then that file. Exit 0 always; the text is data.
        """
        quoted = shlex.quote(name)
        return (
            f"/usr/bin/docker logs --tail {lines} {quoted} 2>&1; "
            f"/usr/bin/docker exec {quoted} tail -n {lines} /var/log/dockerd.err.log 2>&1; true"
        )

    @staticmethod
    def terminate_and_wait(name: str, grace_seconds: int) -> str:
        """SIGTERM the container and wait up to grace_seconds for it to exit (DAH-5101).

        The two halves of `docker stop` without its ending: the image's stop signal (STOPSIGNAL,
        SIGTERM by default, as `docker stop` sends it) and the grace, but no SIGKILL and so no unmount
        yet, which lets the delete wipe the volume once more before the forced removal kills the
        container. Exit 0 = the container exited inside the grace; 124 = still running; any other
        exit = unknown (a Docker API error, a container already gone), to be treated as running.
        """
        quoted = shlex.quote(name)
        return (
            f"s=$(/usr/bin/docker inspect --format '{{{{.Config.StopSignal}}}}' {quoted}) && "
            f'/usr/bin/docker kill --signal "${{s:-SIGTERM}}" {quoted} >/dev/null && '
            f"timeout {grace_seconds} /usr/bin/docker wait {quoted}"
        )

    @staticmethod
    def kill_container_processes(name: str) -> str:
        """SIGKILL a container's init and its containerd shim directly (DAH-2991).

        For a container dockerd cannot kill ("tried to kill container, but did not receive an exit
        event": the process is wedged, typically in uninterruptible I/O on a dead mount), `docker rm -f`
        fails forever and the container keeps its published ports. The executor runs `pid: host` and
        privileged, so the host pids are visible: killing the shim makes containerd report the task
        as exited and dockerd then lets `docker rm -f` through. Before any kill, the pod's own FUSE connections are
        aborted (``fuse_aborted=<ids>|none|skipped``, see ``_FUSE_ABORT_SCRIPT``). Then the container's own cgroup (docker's path for
        its full id) is killed (cgroup.kill; where the kernel has none, the init's death kills the pod's pid namespace
        and the cgroup is thawed and watched; no listed pid is ever signalled), so none of
        the pod's processes outlives it on the host: ``others=killed|none|failed`` (``killed`` only once no live
        process is left in it; ``failed``: one outlived the kill, and the caller
        must then not count the container as removed, see ``processes_left``; ``skipped``: no full id, and then nothing is read or killed). The name is resolved to the full id
        once and every read after it uses the id. The init (only while its cgroup names the container) and its shim
        are bound to pidfds before the FUSE scan and signalled only through them, never by a pid number that may have
        been reused meanwhile (see ``_INIT_BIND_SCAN_KILL_CODE``). The cgroup kill runs even when Docker reports no init pid, which then
        prints ``killed pid=none others=...`` only. Otherwise prints what was killed and
        ``init=alive`` when the init process outlived the SIGKILL (the same pid and start time, not a
        zombie: the wedge), ``init=unknown`` when its start time could not be read from a /proc entry that is still there, else ``init=gone``; exit 0 always.
        """
        quoted = shlex.quote(name)
        # /proc/<pid>/stat after the comm's closing paren: field 1 is the state, field 20 the start time
        stat = "sed 's/.*) //' /proc/$pid/stat 2>/dev/null"
        return (
            # the name is resolved to the full id once; every later read uses that id, so a new container given the same
            # name meanwhile is never read or killed
            f"cid=$(/usr/bin/docker inspect -f '{{{{.Id}}}}' {quoted} 2>/dev/null); "
            "case \"$cid\" in *[!0-9a-f]*) cid= ;; esac; [ ${#cid} -eq 64 ] || cid=; pid=; "
            "[ -n \"$cid\" ] && pid=$(/usr/bin/docker inspect -f '{{.State.Pid}}' \"$cid\" 2>/dev/null); "
            "live=; [ -n \"$pid\" ] && [ \"$pid\" != 0 ] && live=1; "
            # the pod's own FUSE connections are aborted before any kill, whatever Docker reports of the init, so no
            # task blocked on one outlives the kill; bounded, and a scan cut short aborts nothing new. The init and its
            # shim are bound to pidfds before that scan and signalled only through them (_INIT_BIND_SCAN_KILL_CODE)
            "fuse=skipped; started=; shim=; if [ -n \"$cid\" ]; then "
            f"r=$(python3 -c {shlex.quote(_INIT_BIND_SCAN_KILL_CODE)} \"${{live:+$pid}}\" \"$cid\" "
            f"timeout -s KILL {_FUSE_ABORT_SECONDS} nsenter -t 1 -m -C -- /bin/sh -c "
            f"{shlex.quote(_FUSE_ABORT_SCRIPT)} sh \"$cid\" 2>/dev/null); "
            "started=$(printf '%s\\n' \"$r\" | sed -n 's/^started=//p'); "
            "shim=$(printf '%s\\n' \"$r\" | sed -n 's/^shim=//p'); "
            "fuse=$(printf '%s\\n' \"$r\" | sed -n 's/^fuse=//p'); [ -n \"$fuse\" ] || fuse=none; fi; "
            # every other process of the container: the kernel kills the whole cgroup (cgroup.kill), so no pid is
            # matched and then signalled; the host's cgroup tree, entered like gpu_reset's host reads. Runs whatever
            # pid Docker reports: with init gone (pid 0) the container's other processes can still be running
            "others=skipped; if [ -n \"$cid\" ]; then "
            f"others=$(nsenter -t 1 -m -C -- /bin/sh -c {shlex.quote(_CGROUP_KILL_SCRIPT)} sh \"$cid\" 2>/dev/null) "
            "|| others=failed; [ -n \"$others\" ] || others=failed; fi; "
            "if [ -n \"$live\" ]; then "
            f"sleep 3; now=$({stat} | cut -d' ' -f1,20); init=gone; "
            # no /proc entry at all: init exited and was reaped before the lookup, Docker just has not caught up
            "if [ -z \"$started\" ]; then [ -e /proc/$pid ] && init=unknown; "
            "elif [ \"${now#* }\" = \"$started\" ] && [ \"${now%% *}\" != Z ]; then init=alive; fi; "
            "echo \"killed pid=$pid started=$started shim=${shim:-none} fuse_aborted=$fuse others=$others init=$init\"; "
            "else echo \"killed pid=none fuse_aborted=$fuse others=$others\"; fi; true"
        )

    @staticmethod
    def processes_left(direct: str) -> bool:
        """True when a direct kill's output says processes of the container may still run (``others=failed``, or
        ``others=skipped``: no verified full id, so nothing was killed): the container must then not be counted as
        removed, even if a later `docker rm -f` succeeds."""
        return "others=failed" in (direct or "") or "others=skipped" in (direct or "")

    @staticmethod
    def init_state(direct: str) -> str | None:
        """Re-read the init a direct kill reported alive or unknown (its pid and start time from that output):
        prints ``init=alive|unknown|gone`` by the same reading. None when the output names none to re-read."""
        found = re.search(r"pid=(\d+) started=(\d*) .*init=(alive|unknown)\b", direct)
        if found is None:
            return None
        pid, started = found.group(1), found.group(2)
        return (
            f"now=$(sed 's/.*) //' /proc/{pid}/stat 2>/dev/null | cut -d' ' -f1,20); init=gone; "
            f"if [ -z \"{started}\" ]; then [ -e /proc/{pid} ] && init=unknown; "
            f"elif [ \"${{now#* }}\" = \"{started}\" ] && [ \"${{now%% *}}\" != Z ]; then init=alive; fi; "
            "echo \"init=$init\""
        )

    @staticmethod
    def kill_orphaned_task_shim(container_id: str) -> str:
        """SIGKILL the containerd shim still holding the task of a container dockerd reports exited.

        After a dockerd/containerd restart the old shim can outlive dockerd's view of the container,
        and every `docker start` then fails with "AlreadyExists: task <id>". Matches only the shim
        started with `-id <container_id>` (the exact 64-hex id). Its pid and start time are captured
        first, then the container state is re-read: only while it is still exited/created, and only
        that same shim generation, is it killed with its children. A replacement shim started by
        anyone in between has another pid/start time and is never touched. Exit 0 always.
        """
        if not re.fullmatch(r"[0-9a-f]{64}", container_id):
            raise ValueError(f"not a full container id: {container_id!r}")
        # argv0 must be the shim binary, so this shell (whose own cmdline holds the id) never matches
        return (
            "shim=; for d in /proc/[0-9]*; do "
            "c=$(tr '\\0' ' ' 2>/dev/null < $d/cmdline); "
            "case \"${c%% *}\" in *containerd-shim*) case \"$c\" in "
            f"*' -id {container_id} '*) shim=${{d#/proc/}};; esac;; esac; done; "
            "[ -n \"$shim\" ] || { echo 'no shim'; exit 0; }; "
            # field 22 of /proc/<pid>/stat = start time: (pid, start time) names one process
            "gen=$(cut -d' ' -f22 /proc/$shim/stat 2>/dev/null); "
            f"st=$(/usr/bin/docker inspect --format '{{{{.State.Status}}}}' {container_id} 2>&1); "
            "case \"$st\" in exited|created) ;; *) echo \"skipped state=$st\"; exit 0;; esac; "
            "[ -n \"$gen\" ] && [ \"$(cut -d' ' -f22 /proc/$shim/stat 2>/dev/null)\" = \"$gen\" ] "
            "|| { echo 'skipped shim replaced'; exit 0; }; "
            "kids=$(awk -v p=$shim '/^PPid:/ && $2 == p {print FILENAME}' /proc/[0-9]*/status "
            "2>/dev/null | cut -d/ -f3); kill -9 $kids $shim 2>/dev/null; "
            "echo \"killed shim=$shim init=$kids\"; sleep 3; true"
        )

    @staticmethod
    def remove_stale_container_cgroup(container_id: str) -> str:
        """rmdir the cgroup a stopped container's last run left on the host (systemd or cgroupfs driver).

        After a host dockerd restart the old cgroup can stay behind with child cgroups (the renter's
        own nested docker or systemd made them), and every `docker start` then fails writing
        cgroup.procs with "device or resource busy". Only empty cgroups are removed: the kernel
        refuses rmdir of one that holds a process, so nothing running is touched. Re-reads the state
        first and acts only while the container is still exited/created. Prints `removed`, `busy`,
        `no cgroup`, `no host view` or `skipped state=...`; exit 0 always.
        """
        if not re.fullmatch(r"[0-9a-f]{64}", container_id):
            raise ValueError(f"not a full container id: {container_id!r}")
        return (
            # the host's cgroup tree is reachable only when /proc/1 is the host's (host pid namespace)
            "[ /proc/1/root/ -ef / ] && { echo 'no host view'; exit 0; }; "
            f"st=$(/usr/bin/docker inspect --format '{{{{.State.Status}}}}' {container_id} 2>&1); "
            "case \"$st\" in exited|created) ;; *) echo \"skipped state=$st\"; exit 0;; esac; "
            f"found=; for d in /proc/1/root/sys/fs/cgroup/system.slice/docker-{container_id}.scope "
            f"/proc/1/root/sys/fs/cgroup/docker/{container_id}; do [ -d \"$d\" ] || continue; found=1; "
            "find \"$d\" -depth -type d -exec rmdir {} \\; 2>/dev/null; "
            "[ -d \"$d\" ] && { echo busy; exit 0; }; done; "
            "[ -n \"$found\" ] && echo removed || echo 'no cgroup'; true"
        )

    @staticmethod
    def ps_filter(*name_patterns: str, output_format: str = "{{.Names}}") -> str:
        """Build docker ps command with one or more filters."""
        filters = " ".join(f"--filter {shlex.quote(f'name={pattern}')}" for pattern in name_patterns)
        return f"/usr/bin/docker ps -a {filters} --format {shlex.quote(output_format)}"

    @staticmethod
    def host_port_bindings(call_timeout_seconds: int) -> str:
        """Build a command printing each container's name and published host ports, stopped containers included."""
        # a limit per call: the `timeout` of Ubuntu 26.04 kills only its direct child, never a docker under a shell
        docker = f"timeout -s KILL {call_timeout_seconds} /usr/bin/docker"
        # no pipe: a failed `docker ps` must exit non-zero, not read as a host without containers
        return (
            f'ids=$({docker} ps -aq) && {{ [ -z "$ids" ] || {docker} inspect --format '
            "'{{.Name}} {{range $p, $b := .HostConfig.PortBindings}}{{range $b}}{{.HostPort}} {{end}}{{end}}' $ids; }"
        )

    @staticmethod
    def inspect_status(container_id: str) -> str:
        """Build docker inspect command for status."""
        return f"/usr/bin/docker ps -a --filter {shlex.quote(f'id={container_id}')} --format '{{{{.Status}}}}|||{{{{.State}}}}' 2>&1"

    @staticmethod
    def logs(container_id: str) -> str:
        """Build docker logs command."""
        return f"/usr/bin/docker logs {shlex.quote(container_id)} 2>&1 | head -20"

    @staticmethod
    def inspect_exit_code(container_id: str) -> str:
        """Build docker inspect for exit code."""
        return f"/usr/bin/docker inspect {shlex.quote(container_id)} --format '{{{{.State.ExitCode}}}}' 2>&1"

    @staticmethod
    def volume_remove(*volume_names: str) -> str:
        """Build docker volume rm command, tolerating per-volume failures."""
        names = " ".join(shlex.quote(name) for name in volume_names)
        return f"/usr/bin/docker volume rm {names} 2>/dev/null || true"

    @staticmethod
    def volume_remove_strict(volume_name: str) -> str:
        """Build docker volume rm for ONE volume that reports its own exit status and stderr.

        DAH-3436 (review): `volume_remove` masks every failure with `|| true`; the rental probe's
        teardown has to know whether its volume is gone ("No such volume" counts as gone).
        """
        return f"/usr/bin/docker volume rm {shlex.quote(volume_name)}"

    @staticmethod
    def volume_ls_dangling() -> str:
        """Build docker volume ls command listing dangling volume names."""
        return "/usr/bin/docker volume ls -qf dangling=true"

    @staticmethod
    def ps_running(container_name: str) -> str:
        """Build docker ps command to check if container is running.

        Docker's name filter is an unanchored regex: `name=pod_1` also lists `pod_12`. A container
        name is [a-zA-Z0-9_.-], so `.` is its only regex metacharacter.
        """
        pattern = container_name.replace(".", r"\.")
        return f"/usr/bin/docker ps -q -f {shlex.quote(f'name=^/?{pattern}$')}"

    @staticmethod
    def exec_command(container_name: str, command: str, host_env: dict[str, str] | None = None) -> str:
        """Build docker exec command.

        `-u 0` because the exec would otherwise inherit the image's USER and lose
        access to the root-owned paths we write to. Numeric, so it does not need a
        root entry in the image's /etc/passwd (DAH-2534).

        The result runs through the executor host's root shell over SSH, so both
        values are quoted: the container name stays one argv token and the command
        reaches the container's `sh -c` verbatim (a single quote inside it cannot
        end the quoting and continue on the host).

        `host_env` values are host shell words, expanded by the host before the exec (our own constants only,
        never renter or provider text).
        """
        env = "".join(f"-e {name}={value} " for name, value in (host_env or {}).items())
        return (
            f"/usr/bin/docker exec -u 0 -i {env}{shlex.quote(container_name)} "
            f"sh -c {shlex.quote(command)}"
        )


@dataclass
class ContainerDeathDiagnostics:
    """Why a container died, plus host context.

    Shared post-mortem for create-time failures (docker_service) and run-time
    failures (rented_machine checks) so both land in Loki with one flat field
    shape and are queryable together (DAH-2395 / DAH-2193). exit_code / oom_killed
    are top-level, not nested under a state object, so a Loki query filters them
    directly without digging through JSON.
    """

    status: str | None = None
    exit_code: int | None = None
    oom_killed: bool | None = None
    error: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    # how often dockerd's restart policy brought it back, and that policy: a crash loop under it shows here
    restart_count: int | None = None
    restart_policy: str | None = None
    logs_tail: str | None = None
    host_context: dict[str, str] | None = None
    capture_error: str | None = None
    # DAH-2703: the container is not on the host at all any more. Distinguishes a container that
    # something removed from one that merely died — only the former accuses the host.
    container_missing: bool = False

    def to_log_fields(self) -> dict[str, object]:
        """Flatten into the shared Loki field shape used at both call sites."""
        return {
            "container_status": self.status,
            "container_exit_code": self.exit_code,
            "container_oom_killed": self.oom_killed,
            "container_error": self.error,
            "container_started_at": self.started_at,
            "container_finished_at": self.finished_at,
            "container_restart_count": self.restart_count,
            "container_restart_policy": self.restart_policy,
            "container_logs_tail": self.logs_tail,
            "container_host_context": self.host_context,
            "diagnostics_capture_error": self.capture_error,
            "container_missing": self.container_missing,
        }


# Docker reports 128 + signal number when something outside the container terminated its PID 1:
# `docker stop` sends SIGTERM (143), `docker kill` sends SIGKILL (137). A job that died on its own
# exits with the code its own process chose, never with these.
_EXIT_CODES_FROM_AN_EXTERNAL_SIGNAL = frozenset({137, 143})


def stopped_on_the_host(diagnostics: ContainerDeathDiagnostics) -> bool:
    """Whether someone on the host terminated the filler rather than the job dying by itself.

    Fillers run with `restart: unless-stopped`, so anything that merely killed the process would be
    back up by the next probe; a container still sitting in `exited` after an external signal was
    stopped on purpose. An out-of-memory kill carries the same exit code but is the kernel
    reclaiming memory, not a choice the host made, so it is excluded. So is a container docker tried to
    restart and could not (State.Error set, e.g. a GPU device gone after a VM reboot): docker never
    restarts one stopped on purpose.
    """
    if diagnostics.exit_code not in _EXIT_CODES_FROM_AN_EXTERNAL_SIGNAL or diagnostics.error:
        return False
    return not diagnostics.oom_killed


ALPINE_HELPER_IMAGE = "docker.io/library/alpine:3.19"


async def df_available_bytes(ssh_client: asyncssh.SSHClientConnection, host_path: str) -> int:
    """Free bytes on the filesystem holding `host_path`, measured THROUGH the docker daemon.

    Three facts make this non-obvious enough to keep in one place. The validator's SSH session lands
    inside the miner's executor container, so a host path like the docker data root does not exist
    there and a plain df would measure the wrong filesystem — hence the bind-mounted helper container.
    Busybox df has no `--output`, so the request is POSIX `-P`, whose contract is one unwrapped line
    per filesystem. Available is then column 4 of the data line.

    Raises on anything unexpected; callers decide whether that is fatal.
    """
    result = await ssh_client.run(df_command(shlex.quote(host_path)))
    if getattr(result, "exit_status", 0) != 0:
        raise Exception(f"df via helper container failed: {getattr(result, 'stderr', '')}")
    return parse_df_available_bytes(result.stdout or "")


def docker_root_dir_shell() -> str:
    """Sets $root to Docker's data root, printing `ROOTERR\t<exit status> <stderr>` when `docker info`
    gives none. Some hosts' `docker info` prints no DockerRootDir while the volume API answers in the
    same trip, so the root is then read from a local volume's Mountpoint (<root>/volumes/<name>/_data).
    shortcut: a host with no local volume stays unknown (its reason names docker info's error); read the
    root from a throwaway volume if the reasons show such hosts.
    One `docker info` call with stdout and stderr together, the root on its own tagged line: no temporary
    file (a host without a writable /tmp lost the root to it) and no second call (a slow failing docker info
    would cost its time twice)."""
    return (
        "info=\"$(/usr/bin/docker info --format 'DOCKERROOT={{.DockerRootDir}}' 2>&1)\"; info_status=$?; "
        "root=\"$(printf '%s\\n' \"$info\" | sed -n 's/^DOCKERROOT=//p' | head -n 1)\"; "
        'case "$root" in /*) ;; *) '
        "info_err=\"$(printf '%s\\n' \"$info\" | grep -v '^DOCKERROOT=' | head -c 300 | tr '\\n' ' ')\"; "
        "printf 'ROOTERR\\t%s %s\\n' \"$info_status\" \"$info_err\"; "
        "mount=\"$(/usr/bin/docker volume ls -q --filter driver=local | head -n 1 "
        "| xargs -r /usr/bin/docker volume inspect --format '{{.Mountpoint}}')\"; "
        # the name holds no "/", so the last /volumes/ is the one before it
        'case "$mount" in /*/volumes/*/_data) root="${mount%/volumes/*}" ;; *) root="" ;; esac ;; esac; '
    )


def df_command(host_path_shell_word: str) -> str:
    """The helper-container df invocation `df_available_bytes` runs; shared with the volume host
    probe so both measure free disk the same way. `host_path_shell_word` is already a shell word
    (a quoted path, or a variable reference such as `"$root"`)."""
    return (
        f"/usr/bin/docker run --rm -v {host_path_shell_word}:/hostfs:ro "
        f"{ALPINE_HELPER_IMAGE} df -P -B1 /hostfs"
    )


def parse_df_available_bytes(stdout: str) -> int:
    """Column 4 of the data line of a POSIX `df -P -B1` output; raises when the shape is off."""
    lines = stdout.strip().splitlines()
    if len(lines) < 2:
        raise Exception(f"Unexpected df output: {stdout!r}")
    columns = lines[1].split()
    if len(columns) < 4 or not columns[3].isdigit():
        raise Exception(f"Unexpected df output: {stdout!r}")
    return int(columns[3])


# Docker's two ways of saying a container is not on this host any more, in either letter case:
# Docker 29's CLI prints "error: no such object: <name>" where older ones print "Error: No such object: <name>".


def reports_missing_container(message: str, name: str) -> bool:
    """True when Docker's message says exactly this container is not on the host.

    The name must end where a Docker name ends, so "pod1" never matches a line about "pod10",
    and a line about another container never turns this one's error into "absent".
    """
    if not name:
        return False
    pattern = rf"no such (?:object|container): {re.escape(name)}(?![\w.-])"
    return re.search(pattern, message, re.IGNORECASE) is not None


async def collect_container_death_diagnostics(
    ssh_client: asyncssh.SSHClientConnection,
    container_name: str,
    diagnostics: ContainerDeathDiagnostics | None = None,
    read_logs: bool = True,
) -> ContainerDeathDiagnostics:
    """Read why a container died over an already-open SSH session.

    Best effort: every failure folds into `capture_error` instead of raising
    (cancellation excepted). At both call sites this runs right before the
    container is force-removed, and the executor host belongs to the miner —
    losing the rest of the evidence to an exception is worse than a partial
    record. A caller that bounds this with a timeout passes its own `diagnostics`
    so the fields read before the timeout survive it.
    """
    diagnostics = diagnostics if diagnostics is not None else ContainerDeathDiagnostics()
    capture_errors: list[str] = []
    quoted_name = shlex.quote(container_name)

    try:
        inspect_result = await ssh_client.run(
            f"/usr/bin/docker inspect --format '{{{{json .State}}}}{{{{println}}}}{{{{.RestartCount}}}} "
            f"{{{{.HostConfig.RestartPolicy.Name}}}}' {quoted_name}"
        )
        raw_state, _, restart = (inspect_result.stdout or "").strip().partition("\n")
        count, _, policy = restart.strip().partition(" ")
        # the provider controls the host: plain ASCII digits only ("²".isdigit() is True, int() fails)
        diagnostics.restart_count = int(count) if count.isascii() and count.isdigit() and len(count) <= 10 else None
        diagnostics.restart_policy = policy.strip() or None
        if raw_state:
            parsed_state = json.loads(raw_state)
            if isinstance(parsed_state, dict):
                diagnostics.status = parsed_state.get("Status")
                diagnostics.exit_code = parsed_state.get("ExitCode")
                diagnostics.oom_killed = parsed_state.get("OOMKilled")
                diagnostics.error = parsed_state.get("Error")
                diagnostics.started_at = parsed_state.get("StartedAt")
                diagnostics.finished_at = parsed_state.get("FinishedAt")
            else:
                capture_errors.append(f"inspect: non-object state JSON: {parsed_state!r}")
        else:
            stderr = (getattr(inspect_result, "stderr", "") or "").strip()
            diagnostics.container_missing = reports_missing_container(stderr, container_name)
            capture_errors.append(f"inspect: {stderr or 'empty stdout'}")
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        capture_errors.append(f"inspect: {exc}")

    # a removed container's log went with it: `2>&1` would store docker's "No such container" as its output
    # read_logs=False: a renter workload still running may print its own secrets; its output stays off our logs
    if read_logs and not diagnostics.container_missing:
        try:
            logs_result = await ssh_client.run(
                f"/usr/bin/docker logs --tail {_CONTAINER_DEATH_LOG_TAIL_LINES} {quoted_name} 2>&1 || true"
            )
            tail = (logs_result.stdout or "")[-_CONTAINER_DEATH_LOG_MAX_CHARS:]
            diagnostics.logs_tail = tail or None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            capture_errors.append(f"logs: {exc}")

    host_context = await _collect_host_context(ssh_client)
    diagnostics.host_context = host_context or None

    if capture_errors:
        diagnostics.capture_error = "; ".join(capture_errors)

    return diagnostics


async def _collect_host_context(ssh_client: asyncssh.SSHClientConnection) -> dict[str, str]:
    """Executor-host context that separates a real container death from a host reboot
    or executor-container restart.

    Two independent signals:
      - `host_boot_time` from `uptime -s` — if it is close to the container's FinishedAt,
        the host likely rebooted and the container did not come back up on its own.
      - `executor_container_started_at` — if far newer than `host_boot_time`, the executor
        container itself restarted (watchtower, compose restart, autoheal) without a full
        host reboot. The executor container is located via the compose service label so the
        lookup survives renames.

    All failures are swallowed into `*_error` fields — this runs on the already-open SSH
    session, so we prefer empty signal over raising and losing the rest of the event.
    """
    host_context: dict[str, str] = {}

    try:
        uptime_result = await ssh_client.run("uptime -s")
        boot_time = (uptime_result.stdout or "").strip()
        if boot_time:
            host_context["host_boot_time"] = boot_time
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        host_context["host_boot_error"] = str(exc)

    try:
        name_cmd = (
            "/usr/bin/docker ps -a "
            "--filter label=com.docker.compose.service=executor "
            "--format '{{.Names}}' | head -n 1"
        )
        name_result = await ssh_client.run(name_cmd)
        executor_names = (name_result.stdout or "").strip().splitlines()[0:1]
        executor_name = executor_names[0] if executor_names else ""
        if executor_name:
            quoted_executor = shlex.quote(executor_name)
            start_cmd = (
                f"/usr/bin/docker inspect --format '{{{{.State.StartedAt}}}}' {quoted_executor}"
            )
            start_result = await ssh_client.run(start_cmd)
            started_at = (start_result.stdout or "").strip()
            if started_at:
                host_context["executor_container_name"] = executor_name
                host_context["executor_container_started_at"] = started_at
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        host_context["executor_container_error"] = str(exc)

    return host_context
