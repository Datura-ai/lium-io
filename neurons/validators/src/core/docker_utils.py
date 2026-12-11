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


# the host's CPU picks the DinD probe image when the command runs there (DAH-5863)
_DIND_IMAGE_FOR_HOST_CPU = (
    f'"$([ "$(uname -m)" = aarch64 ] && echo {DOCKER_DIND_IMAGE_AARCH64} || echo {DOCKER_DIND_IMAGE})"'
)

# The direct kill's FUSE scan may take this long from the command's start, then the kill runs regardless: the tightest
# caller (an edit's kill wait, _PARK_KILL_WAIT_SECONDS = 30) still has 15 s for the inspects, the kill and its 3 s sleep.
_FUSE_SCAN_SECONDS = 15
# A mount table longer than this is not read further: a real host or pod table holds a few thousand lines at most.
_FUSE_TABLE_LINE_CAP = 20000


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
            f"-p {int(port)}:22 {_DIND_IMAGE_FOR_HOST_CPU} sh -c {shlex.quote(inner)}"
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
        as exited and dockerd then lets `docker rm -f` through. A process blocked on a FUSE mount whose
        daemon no longer answers sleeps uninterruptibly and outlives any SIGKILL, so first the FUSE
        connections mounted in any mount namespace of the container's processes or their threads (its cgroup, trusted only while it
        names the container's id) are aborted (fusectl ``abort``), in one bounded pass with no fork per process;
        one any other mount namespace also has (the host's, the executor's, another pod's) is never touched, and an
        incomplete or late read aborts nothing. The abort runs before any kill and needs no live init: the
        container's processes come from its own cgroup on the host (docker's path for its full id). Prints what
        was killed and ``init=alive`` when the init process outlived the SIGKILL (the same pid and start time, not a
        zombie: the wedge), ``init=unknown`` when its start time could not be read from a /proc entry that is still there,
        else ``init=gone``; with no init pid, ``killed pid=none`` and what was aborted; exit 0 always.
        """
        quoted = shlex.quote(name)
        # /proc/<pid>/stat after the comm's closing paren: field 1 is the state, field 20 the start time
        stat = "sed 's/.*) //' /proc/$pid/stat 2>/dev/null"
        # FUSE connection ids (the fusectl dir name: the mount's dev_t, major<<20|minor) from mountinfo lines, space-separated;
        # %d so a large major never prints in exponent form
        fuse_ids = (
            "awk '{for(i=7;i<=NF;i++) if($i==\"-\"){t=$(i+1); "
            "if(t==\"fuse\"||t==\"fuseblk\"||t~/^fuse[.]/){split($3,d,\":\"); printf \"%d \", d[1]*1048576+d[2]} break}}'"
        )
        # The container's thread ids from its own cgroup and every sub-cgroup the pod made, in the host's cgroup tree (entered
        # as lio#2694's cgroup kill does): docker's two paths for the full id, v2 (cgroup.threads) and the v1 freezer tree
        # (tasks). Walked by relative cd, so no path length limits it; any read that fails ends without WALKEND.
        walk = (
            "w() { cd -P -- \"$1\" || exit 1; f=cgroup.threads; [ -e tasks ] && f=tasks; "
            "while IFS= read -r t; do echo \"$t\"; done < \"$f\" || exit 1; "
            "for d in * .[!.]* ..?*; do if [ -d \"$d\" ] && [ ! -L \"$d\" ]; then w \"$d\"; fi; done; cd -P .. || exit 1; }; "
            "for r in \"/sys/fs/cgroup/system.slice/docker-$1.scope\" \"/sys/fs/cgroup/docker/$1\" "
            "\"/sys/fs/cgroup/freezer/system.slice/docker-$1.scope\" \"/sys/fs/cgroup/freezer/docker/$1\"; do "
            "if [ -d \"$r\" ]; then (w \"$r\") || exit 1; fi; done; echo WALKEND"
        )
        # a stat error is a vanished path only when the kernel says so; anything else is a failed read
        gone = "$0 ~ /: (No such file or directory|No such process)$/"
        # One pass, no fork per process. Input: the listed /proc/<pid>/task/<tid>/ns/mnt paths (to ENDL), the pod's thread
        # ids (to WALKEND), then "S <nsfs inode> <path>" stat lines, stat's errors and xargs' status (XR). A namespace with any
        # member outside the pod is shared: none of its connections is aborted. Each namespace's table is read once, through
        # its first listed member, at most `cap` lines: past that, another's namespace aborts nothing and the pod's adds no
        # ids. Prints V (re-stat: must still be the same inode) for every table read, C (re-stat: must be gone or elsewhere)
        # for each member of another's namespace whose table did not read, then OWN, SHR and DONE, only when every listed
        # path was stat'ed or reported vanished.
        scan = (
            "function fu(f,  l,a,n,i,t,d,s,r,c) { s = \" \"; c = 0; over = 0; while ((r = (getline l < f)) > 0) { "
            "if (++c > cap) { over = 1; break } n = split(l, a, \" \"); "
            "for (i = 7; i <= n; i++) if (a[i] == \"-\") { t = a[i+1]; if (t == \"fuse\" || t == \"fuseblk\" || t ~ /^fuse[.]/) "
            "{ split(a[3], d, \":\"); s = s sprintf(\"%d \", d[1]*1048576 + d[2]) } break } } close(f); return r < 0 ? \"\" : s } "
            "BEGIN { q = \"\\047\" } "
            "sec == 0 { if ($0 == \"ENDL\") sec = 1; else if ($0 != \"\") L[$0] = 1; next } "
            "sec == 1 { if ($0 == \"WALKEND\") { sec = 2; w = 1 } else if ($0 ~ /^[0-9]+$/) M[$0] = 1; else bad = 1; next } "
            "/^XR / { x = $2; next } "
            "/^S [0-9]+ / { i = $2; p = $3; seen[p] = 1; t = p; sub(/\\/ns\\/mnt$/, \"\", t); d = t \"/\"; sub(/.*\\//, \"\", t); "
            "if (t in M) { pod[i] = 1; P[t] = 1 } else out[i] = 1; if ((i in tab) || (i in big)) next; "
            "m = fu(d \"mountinfo\"); if (over) { big[i] = 1; next } "
            "if (m == \"\") { cand[i] = cand[i] \" \" p; next } tab[i] = m; via[i] = p; next } "
            f"{{ a = index($0, q); b = substr($0, a + 1); e = index(b, q); if (a && e && {gone}) {{ seen[substr(b, 1, e - 1)] = 1; next }} bad = 1 }} "
            "END { if (!w || bad || (x != \"0\" && x != \"123\")) exit; for (p in L) if (!(p in seen)) exit; "
            "for (i in out) { if (i in big) exit; if (i in tab) sh = sh tab[i]; "
            "else { n = split(cand[i], a, \" \"); for (j = 1; j <= n; j++) print \"C\", i, a[j] } } "
            "for (i in tab) print \"V\", i, via[i]; for (t in P) print \"P\", t; "
            "for (i in pod) if (!(i in out) && !(i in big) && (i in tab)) o = o tab[i]; "
            "print \"OWN\" o; print \"SHR\" sh; print \"DONE\" }"
        )
        # the re-stat's verdict: a table read through a path that no longer holds the listed inode (gone included: the pid
        # may have been reused) is not trusted; a member whose table did not read must be gone or in another namespace.
        # Input: the scan (P = a task id counted as the pod's when stat'ed), ENDO, a second walk of the pod's cgroup taken
        # after the tables were read (to WALKEND), then the re-stat. A P id missing from the second walk may be an id
        # another's task took over between the first walk and the stat: nothing is aborted.
        recheck = (
            "BEGIN { q = \"\\047\" } "
            "s == 0 { if ($0 == \"ENDO\") s = 1; else if ($1 == \"V\" || $1 == \"C\") { k[$3] = $1; want[$3] = $2 } "
            "else if ($1 == \"P\") need[$2] = 1; next } "
            "s == 1 { if ($0 == \"WALKEND\") { s = 2; w = 1 } else if ($0 ~ /^[0-9]+$/) M2[$0] = 1; else bad = 1; next } "
            "/^XR / { x = $2; next } "
            "/^S [0-9]+ / { got[$3] = $2; next } "
            f"{{ a = index($0, q); b = substr($0, a + 1); e = index(b, q); if (a && e && {gone}) {{ van[substr(b, 1, e - 1)] = 1; next }} bad = 1 }} "
            "END { if (!w || bad || (x != \"0\" && x != \"123\")) exit; for (t in need) if (!(t in M2)) exit; for (p in k) { "
            "if (p in got) { if (k[p] == \"V\" && got[p] != want[p]) exit; if (k[p] == \"C\" && got[p] == want[p]) exit } "
            "else if (!(p in van) || k[p] == \"V\") exit } print \"CLEAN\" }"
        )
        # every stage runs under one deadline taken at the command's start; once it is spent, no further stage starts
        left = "left() { n=$(date +%s); case \"$n$end\" in ''|*[!0-9]*) return 1;; esac; l=$((end - n)); [ \"$l\" -gt 0 ]; }; "

        return (
            f"end=$(date +%s); case \"$end\" in ''|*[!0-9]*) end=;; *) end=$((end + {_FUSE_SCAN_SECONDS}));; esac; {left}"
            f"pid=$(/usr/bin/docker inspect -f '{{{{.State.Pid}}}}' {quoted} 2>/dev/null); "
            f"cid=$(/usr/bin/docker inspect -f '{{{{.Id}}}}' {quoted} 2>/dev/null); "
            "case \"$cid\" in *[!0-9a-f]*) cid=;; esac; [ ${#cid} -eq 64 ] || cid=; "
            # The FUSE abort, before any kill and whatever Docker says of the init. The host's tables must read, the listing
            # must end with its marker, every stage must finish inside the deadline and the re-stat must come back CLEAN, or
            # nothing is aborted (the kill then runs exactly as before).
            "own=; shared=; fuse=; verdict=; "
            "[ -n \"$cid\" ] && left && host=$(timeout -s KILL $l cat /proc/1/mountinfo /proc/self/mountinfo 2>/dev/null) "
            f"&& left && walk=$(timeout -s KILL $l nsenter -t 1 -m -C -- /bin/sh -c {shlex.quote(walk)} sh \"$cid\" 2>/dev/null) "
            "&& case \"$walk\" in *WALKEND) true;; *) false;; esac "
            # the glob stops at the task dirs, so a task whose ns entry cannot be looked up is still listed (and its stat fails)
            "&& list=$(printf '%s/ns/mnt\\n' /proc/[0-9]*/task/[0-9]*; echo LISTEND) "
            "&& case \"$list\" in *LISTEND) list=${list%LISTEND};; *) false;; esac "
            "&& left && seen=$(printf '%s' \"$list\" | LC_ALL=C timeout -s KILL $l xargs -r stat -L -c 'S %i %n' 2>&1; echo \"XR $?\") "
            f"&& left && scan=$(printf '%s\\nENDL\\n%s\\n%s\\n' \"$list\" \"$walk\" \"$seen\" | timeout -s KILL $l awk -v cap={_FUSE_TABLE_LINE_CAP} '{scan}') "
            "&& case \"$scan\" in *DONE) true;; *) false;; esac "
            f"&& left && walk2=$(timeout -s KILL $l nsenter -t 1 -m -C -- /bin/sh -c {shlex.quote(walk)} sh \"$cid\" 2>/dev/null) "
            "&& case \"$walk2\" in *WALKEND) true;; *) false;; esac "
            "&& left && chk=$(printf '%s\\n' \"$scan\" | sed -n 's/^[VC] [0-9]* //p' "
            "| LC_ALL=C timeout -s KILL $l xargs -r stat -L -c 'S %i %n' 2>&1; echo \"XR $?\") "
            f"&& left && verdict=$(printf '%s\\nENDO\\n%s\\n%s\\n' \"$scan\" \"$walk2\" \"$chk\" | timeout -s KILL $l awk '{recheck}') "
            "&& [ \"$verdict\" = CLEAN ] && left && hid=$(printf '%s\\n' \"$host\" | timeout -s KILL $l "
            f"{fuse_ids}) && own=$(printf '%s\\n' \"$scan\" | sed -n 's/^OWN//p') "
            "&& shared=\" $hid $(printf '%s\\n' \"$scan\" | sed -n 's/^SHR//p') \"; "
            "[ \"$verdict\" = CLEAN ] || own=; "
            "for c in $own; do case \"$shared ,$fuse\" in *\" $c \"*|*\",$c,\"*) continue;; esac; "
            "for d in /proc/1/root/sys/fs/fuse/connections /sys/fs/fuse/connections; do "
            "[ -e \"$d/$c/abort\" ] || continue; { echo 1 > \"$d/$c/abort\"; } 2>/dev/null && fuse=\"$fuse$c,\"; break; "
            "done; done; "
            "if [ -n \"$pid\" ] && [ \"$pid\" != 0 ]; then "
            f"started=$({stat} | cut -d' ' -f20); "
            "shim=$(awk '/^PPid:/{print $2}' /proc/$pid/status 2>/dev/null); "
            "kill -9 $pid 2>/dev/null; "
            "if [ -n \"$shim\" ] && grep -qa containerd-shim /proc/$shim/cmdline 2>/dev/null; "
            "then kill -9 $shim 2>/dev/null; else shim=; fi; "
            f"sleep 3; now=$({stat} | cut -d' ' -f1,20); init=gone; "
            # no /proc entry at all: init exited and was reaped before the lookup, Docker just has not caught up
            "if [ -z \"$started\" ]; then [ -e /proc/$pid ] && init=unknown; "
            "elif [ \"${now#* }\" = \"$started\" ] && [ \"${now%% *}\" != Z ]; then init=alive; fi; "
            "echo \"killed pid=$pid started=$started shim=${shim:-none} fuse_aborted=${fuse:-none} init=$init\"; "
            "else echo \"killed pid=none fuse_aborted=${fuse:-none}\"; fi; true"
        )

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
    def host_port_bindings() -> str:
        """Build a command printing each container's name and published host ports, stopped containers included."""
        # no pipe: a failed `docker ps` must exit non-zero, not read as a host without containers
        return (
            'ids=$(/usr/bin/docker ps -aq) && { [ -z "$ids" ] || /usr/bin/docker inspect --format '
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
    def exec_command(container_name: str, command: str) -> str:
        """Build docker exec command.

        `-u 0` because the exec would otherwise inherit the image's USER and lose
        access to the root-owned paths we write to. Numeric, so it does not need a
        root entry in the image's /etc/passwd (DAH-2534).

        The result runs through the executor host's root shell over SSH, so both
        values are quoted: the container name stays one argv token and the command
        reaches the container's `sh -c` verbatim (a single quote inside it cannot
        end the quoting and continue on the host).
        """
        return (
            f"/usr/bin/docker exec -u 0 -i {shlex.quote(container_name)} "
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
