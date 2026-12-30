"""The pinned static OpenSSH a rented pod gets when its image has no sshd.

The binaries are built by .github/workflows/static-sshd.yml from assets/static_sshd/versions.env and committed per
architecture with their SHA256SUMS. A pod that runs them carries that SHA256SUMS as its stamp, so the validator can
tell which build a pod runs: a create or restart copies the current pin, and a pin marked CRITICAL=1 is also pushed
into running pods (StaticSshdPushCheck).
"""

from __future__ import annotations

import functools
import hashlib
import shlex
from dataclasses import dataclass
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent / "assets" / "static_sshd"
IN_CONTAINER_DIR = "/opt/lium/ssh"
# the executor keeps one verified copy per build, so a create hands the files over from there instead of streaming
# ~26 MB through the validator each time. In the executor container's own writable layer (the SSH session runs there
# as root, as /var/lib/lium in executor/src does), not on the host's root, which a host may keep read-only. The executor
# image ships the build of its release there (executor/Dockerfile); after a newer pin the next create uploads it.
HOST_CACHE_DIR = "/var/lib/lium/static_sshd"
# host_install_command's exit status when the host has no verified copy of the build yet
HOST_CACHE_MISSING = 7
FILES = ("sshd", "sshd-session", "sshd-auth", "sftp-server", "ssh-keygen")
_ARCHES = {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64"}
# in IN_CONTAINER_DIR while a pushed build is installed but its sshd is not yet reloaded onto it (INSTALL_SCRIPT)
RELOAD_PENDING = "reload-pending"

# arch, whether the image brings its own sshd (the bootstrap's get_sshd_binary), then the stamp of the build it runs
PROBE_SCRIPT = (
    'echo "arch=$(uname -m 2>/dev/null)"; '
    "if [ -x /usr/sbin/sshd ] || command -v sshd >/dev/null 2>&1; then echo image_sshd=1; else echo image_sshd=0; fi; "
    f"if [ -e {IN_CONTAINER_DIR}/{RELOAD_PENDING} ]; then echo {RELOAD_PENDING}; "
    f"else cat {IN_CONTAINER_DIR}/SHA256SUMS 2>/dev/null || true; fi"
)
# one file from stdin, staged next to the live one as <name>.new: the live build is never touched here. Only a
# matching sha256 stages it: an image with no sha256sum (coreutils, busybox) is refused, never trusted on a weaker check.
COPY_SCRIPT = (
    'set -eu; d="$1"; n="$2"; h="$3"; mkdir -p "$d"; cat > "$d/$n.new"; '
    'set -- $(sha256sum "$d/$n.new" 2>/dev/null) ""; '
    'if [ "$1" != "$h" ]; then rm -f "$d/$n.new"; exit 1; fi; '
    'chmod 755 "$d/$n.new"'
)
# the last step, run only once every file is staged: renames all of them and their SHA256SUMS (stdin) into place
# together, so the live files always match the live SHA256SUMS that the bootstrap checks (a running sshd keeps its old
# inode). Renames in one dir need no space, so a failed copy leaves the previous build whole. With "pending" ($2) it
# first marks the pod as not yet reloaded: the probe then reads RELOAD_PENDING instead of the new stamp, so a push
# whose reload fails is retried; the push clears the mark after the reload (CLEAR_PENDING_SCRIPT).
INSTALL_SCRIPT = (
    'set -eu; d="$1"; cat > "$d/SHA256SUMS.new"; '
    f'if [ "${{2:-}}" = pending ]; then : > "$d/{RELOAD_PENDING}"; fi; '
    f'for n in {" ".join(FILES)}; do [ -x "$d/$n.new" ] || exit 1; done; '
    f'for n in {" ".join(FILES)}; do mv -f "$d/$n.new" "$d/$n"; done; '
    'mv -f "$d/SHA256SUMS.new" "$d/SHA256SUMS"'
)
CLEAR_PENDING_SCRIPT = f'rm -f "$1/{RELOAD_PENDING}"'
# SIGHUP makes the listener re-exec itself from the new file; open sessions keep the old one until they end.
# /proc/PID/exe reads "<path> (deleted)" once the file was replaced, hence the prefix match. Prints "reloaded" and
# exits 0 only when the signal reached our sshd; any other case exits non-zero so the push is retried.
# With nothing listening on port 22 there is nothing to reload: the files are in place, so it succeeds and the stamp
# gets written; otherwise the missing stamp would keep the restart from ever starting sshd again.
RELOAD_SCRIPT = (
    'if [ -r /proc/net/tcp ] && ! grep -qsE ":0016 0+:0+ 0A " /proc/net/tcp /proc/net/tcp6; then '
    "echo reloaded; exit 0; fi; "
    f'p=$(cat /run/sshd.pid 2>/dev/null) || exit 3; case "$(readlink /proc/$p/exe 2>/dev/null)" in '
    f'{IN_CONTAINER_DIR}/sshd|"{IN_CONTAINER_DIR}/sshd (deleted)") kill -HUP "$p" && echo reloaded;; *) exit 4;; esac'
)
# The pod's ssh setup lock, the one sshd_bootstrap.sh holds while it installs, prepares and starts sshd (the
# bootstrap's fallback and every watchdog restart). A push holds it from its first copy to the reload, so the pod's
# own sshd start never interleaves with it. It waits up to $2 seconds for the bootstrap; a lock older than $3 seconds was
# left by a validator that died mid-push and is taken over.
LOCK_DIR = "/run/lium-ssh-setup.lock"
LOCK_WAIT_SECONDS = 60
LOCK_STALE_SECONDS = 1800
LOCK_SCRIPT = (
    'd="$1"; w=0; while ! mkdir "$d" 2>/dev/null; do '
    'm=$(stat -c %Y "$d" 2>/dev/null) && [ $(( $(date +%s) - m )) -gt "$3" ] && rmdir "$d" 2>/dev/null && continue; '
    '[ "$w" -ge "$2" ] && exit 1; sleep 1; w=$((w + 1)); done'
)
UNLOCK_SCRIPT = 'rmdir "$1" 2>/dev/null || true'
# The renter's environment lines from stdin. An image's own sshd loads /etc/environment through PAM (pam_env); the
# static build has no PAM, so on a pod that runs it (stamp present) the same lines also go to root's
# ~/.ssh/environment, which it reads with PermitUserEnvironment (sshd_bootstrap.sh write_static_sshd_config).
# PATH is the image's own, which docker exec hands this script: sshd starts a session without it, and pytorch/pytorch
# keeps python in /opt/conda/bin. The profile.d file is for Debian and Alpine, whose /etc/profile sets PATH anew; 00-
# runs it first, so a folder that the image's own profile.d files add still comes before.
# A session keeps the folders it already has: the ones ahead of the first folder it shares with the image stay ahead,
# the others follow the image's, an entry that is no absolute folder (empty = the working directory) always does.
# The last PATH line of /etc/environment wins, so ours takes in the image's own line, read the way pam_env reads it: a
# line that ends in a backslash goes on in the next one that is neither empty nor a comment, and # ends it anywhere.
# A last line without its newline or with an open backslash would swallow ours: it is ended first, and kept.
# pam_env cannot take a newline (one at the end is dropped), a # or more than 1,023 characters. sshd's own file is on
# the renter's volume and may hold an earlier image's PATH, so there is a PATH line then too: the image's, its own
# line there, or the system folders.
# sshd ends every session when that file has more than 1,000 lines: a file that full gets no PATH line from us.
# Shell builtins only up to the login file: an image may lack sed, and that file may not be writable.
# The login file works in a subshell, so a renter's variable of the same name keeps its value; the ":" at the end
# keeps a newline there, which $(...) would drop.
MERGE_PATH_SCRIPT = (
    'lium_lead=; lium_tail=; lium_shared=; lium_rest="${PATH:+$PATH:}"; '
    'while [ -n "$lium_rest" ]; do lium_dir="${lium_rest%%:*}"; lium_rest="${lium_rest#*:}"; '
    'case ":$lium_path:" in (*":$lium_dir:"*) case "$lium_dir" in (/*) lium_shared=1;; esac; continue;; esac; '
    'case "$lium_shared$lium_dir" in (/*) lium_lead="$lium_lead$lium_dir:";; '
    '(*) case "$lium_tail:" in (*":$lium_dir:"*) ;; (*) lium_tail="$lium_tail:$lium_dir";; esac;; '
    'esac; done; PATH="$lium_lead$lium_path$lium_tail"'
)
ENVIRONMENT_SCRIPT = (
    'image="$PATH"; old=; end=; entry=; if [ -r /etc/environment ]; then '
    """while read -r line || { [ -n "$line" ] && end='\\n'; }; do case "$line" in ""|"#"*) continue;; esac; """
    r"""more=; case "$line" in *"#"*) line="${line%%"#"*}";; *\\) line="${line%?}"; more=1;; esac; entry="$entry$line"; """
    'case "$entry" in PATH=*|"export PATH="*) old="${entry#*PATH=}";; esac; [ -n "$more" ] || entry=; '
    "done < /etc/environment; fi; "
    r"""while :; do case "$old" in *[[:space:]]) old="${old%?}";; *) break;; esac; done; """
    r"""case "$old" in [\"\']*) old="${old#?}"; case "$old" in *[\"\']) old="${old%?}";; esac;; esac; """
    f'lium_path="$image"; PATH="$old"; {MERGE_PATH_SCRIPT}; new="$PATH"; PATH="$image"; '
    # the login file holds the image's PATH in single quotes; without the file the environment lines still go out
    r"""q="'"; quoted=; rest="$image"; while :; do case "$rest" in """
    r"""*"$q"*) quoted="$quoted${rest%%"$q"*}$q\\$q$q"; rest="${rest#*"$q"}";; *) break;; esac; done; """
    "f=/etc/profile.d/00-lium-path.sh; { mkdir -p /etc/profile.d; "
    r"""printf '%s\n' 'export PATH="$(' "lium_path=$q$quoted$rest$q" """
    f"""'{MERGE_PATH_SCRIPT}; printf %s: "$PATH")"; PATH="${{PATH%:}}"' > "$f" || rm -f "$f"; }} 2>/dev/null; """
    'for new in "$new" "$image" "$old" /usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin; do '
    """new="${new%"\n"}"; case "$new" in ""|*"\n"*|*"#"*) continue;; """
    r"""*\\|*\\[[:blank:]]) new="$new/";; esac; [ "${#new}" -gt 1000 ] || break; done; """  # "/": no open backslash
    r"""if [ -n "$end$entry" ]; then { printf "$end"; [ -z "$entry" ] || printf 'x\n%s\n' "$entry"; } >> /etc/environment; fi; """
    r"""printf 'PATH=%s\n' "$new" >> /etc/environment; """
    f"if [ -f {IN_CONTAINER_DIR}/SHA256SUMS ]; then "
    'vars="$(cat; echo x)"; vars="${vars%x}"; count=1; rest="$vars"; '
    """while [ -n "$rest" ]; do count=$((count + 1)); case "$rest" in *"\n"*) rest="${rest#*"\n"}";; *) rest=;; esac; done; """
    "mkdir -p /root/.ssh; f=/root/.ssh/environment; if [ -r $f ]; then end=; "  # a last line without its newline, here too
    """while read -r line || { [ -n "$line" ] && end=1; }; do count=$((count + 1)); done < $f; [ -z "$end" ] || echo >> $f; fi; """
    r"""[ "$count" -gt 1000 ] || printf 'PATH=%s\n' "$new" >> $f; """
    r"""printf %s "$vars" | tee -a /etc/environment >> $f; """
    "else cat >> /etc/environment; fi"
)


class CopyFailed(Exception):
    """A step of the copy into the pod failed: the pod's files may be missing, from an older build or mixed."""


@dataclass(frozen=True)
class StaticSshdBuild:
    arch: str
    files: dict[str, bytes]
    sums: str

    def copy_steps(self, *, reload_pending: bool = False) -> list[tuple[tuple[str, ...], bytes]]:
        """(argv, stdin) for each in-container exec that installs this build: one staging step per file, then the step
        that puts them and their SHA256SUMS in place together. ``reload_pending``: a push onto a running sshd."""
        steps = [
            (
                ("sh", "-c", COPY_SCRIPT, "lium-static-sshd", IN_CONTAINER_DIR, name, hashlib.sha256(data).hexdigest()),
                data,
            )
            for name, data in self.files.items()
        ]
        install = ("sh", "-c", INSTALL_SCRIPT, "lium-static-sshd", IN_CONTAINER_DIR)
        steps.append(((*install, "pending") if reload_pending else install, self.sums.encode()))
        return steps

    @property
    def host_dir(self) -> str:
        return f"{HOST_CACHE_DIR}/{self.arch}-{hashlib.sha256(self.sums.encode()).hexdigest()[:16]}"

    @property
    def _pinned_sums(self) -> str:
        """A host command that prints this build's pinned SHA256SUMS, sent from the validator on one line. The
        host's own SHA256SUMS file is provider-writable, so it never vouches for the copy or becomes the pod's stamp."""
        if "\\" in self.sums:  # printf %b would read a backslash as an escape and print a different manifest
            raise ValueError("pinned SHA256SUMS contains a backslash")
        return f"printf %b {shlex.quote(self.sums.replace(chr(10), chr(92) + 'n'))}"

    def host_install_command(self, container_name: str) -> str:
        """One host command that runs copy_steps() into the container from the host's copy of this build: the same
        in-container staging, hash checks and install, with the files read on the host. Exits HOST_CACHE_MISSING when
        the host's copy is absent or does not match the pinned SHA256SUMS (upload it with host_upload_steps), 1 when
        a copy step fails. Each step's exec is retried when the runtime refused it before it ran, with the streamed
        copy's delays and markers (rental_docker_sdk._is_transient_oci_exec_result)."""
        lines = [
            f"d={shlex.quote(self.host_dir)}",
            f'(cd "$d" && {self._pinned_sums} | sha256sum -c -) >/dev/null 2>&1 || exit {HOST_CACHE_MISSING}',
            'e=$(mktemp) || exit 1; trap \'rm -f "$e"\' EXIT',
            # r <host file, or - for the pinned SHA256SUMS> <exec argv...>: one step, its stdin re-read on each try.
            # Both streams go to $e: docker prints the runtime's refusal on stdout (the SDK check reads both too)
            "r() { f=$1; shift; for w in 0 1 2 4 8; do sleep $w; "
            f'if [ "$f" = - ]; then {self._pinned_sums} | "$@" >"$e" 2>&1; else "$@" < "$d/$f" >"$e" 2>&1; fi '
            "&& return 0; "
            "grep -qi 'oci runtime exec failed' \"$e\" && "
            "grep -qiE 'executing setns process caused|cgroup\\.procs|init\\.scope \\(deleted\\)' \"$e\" || break; "
            'done; cat "$e" >&2; return 1; }',
        ]
        for argv, _ in self.copy_steps():
            # as root like the streamed copy's execs (DAH-2534): an image USER cannot create IN_CONTAINER_DIR
            exec_ = f"/usr/bin/docker exec -u 0 -i {shlex.quote(container_name)} {shlex.join(argv)}"
            source = shlex.quote(argv[5]) if argv[2] == COPY_SCRIPT else "-"
            lines.append(f"r {source} {exec_} || exit 1")
        return "\n".join(lines)

    def host_staging_dir(self, token: str) -> str:
        return f"{self.host_dir}.up-{token}"

    def host_discard_command(self, token: str) -> str:
        """Removes this upload's own staging dir, left when host_upload_steps stopped before its rename."""
        return f"rm -rf {shlex.quote(self.host_staging_dir(token))}"

    def host_upload_steps(self, token: str) -> list[tuple[str, bytes | None]]:
        """(command, stdin) that put this build on the host once: each file into a private staging dir, then a check
        of the whole set against SHA256SUMS before the dir is renamed into place. A host that already holds a good
        copy (another create got there first) keeps it."""
        d = shlex.quote(self.host_dir)
        t = shlex.quote(self.host_staging_dir(token))
        old = shlex.quote(f"{self.host_dir}.old-{token}")
        good = f"(cd {d} && {self._pinned_sums} | sha256sum -c -) >/dev/null 2>&1"
        steps: list[tuple[str, bytes | None]] = [(f"rm -rf {t} && mkdir -p {t}", None)]
        steps += [(f"cat > {t}/{name}", data) for name, data in self.files.items()]
        steps.append((f"cat > {t}/SHA256SUMS", self.sums.encode()))
        # A dir that verifies is never removed or moved: another create may be installing from it. The rename only
        # lands where no copy is (mv -T refuses a non-empty dir); a copy that does not verify is moved aside under the
        # cache dir's lock, re-checked there, so two uploads never swap out each other's published copy.
        replace = (
            f"if {good}; then rm -rf {t}; "
            f"else mv -T {d} {old}; mv -T {t} {d} 2>/dev/null || rm -rf {t}; rm -rf {old}; fi"
        )
        steps.append((
            f"set -e; cd {t}; sha256sum -c SHA256SUMS >/dev/null; chmod 755 {' '.join(FILES)}; cd /; "
            f"if {good}; then rm -rf {t}; exit 0; fi; "
            f"mv -T {t} {d} 2>/dev/null && exit 0; "
            f"flock {shlex.quote(HOST_CACHE_DIR)} sh -c {shlex.quote(replace)}",
            None,
        ))
        return steps


@dataclass(frozen=True)
class PodProbe:
    arch: str | None
    image_sshd: bool
    stamp: str


def parse_probe(stdout: str) -> PodProbe:
    lines = (stdout or "").splitlines()
    head = dict(line.split("=", 1) for line in lines[:2] if "=" in line)
    return PodProbe(
        arch=_ARCHES.get(head.get("arch", "").strip()),
        image_sshd=head.get("image_sshd", "1").strip() != "0",
        stamp="\n".join(lines[2:]).strip(),
    )


@functools.cache
def load_build(arch: str | None, assets_dir: Path = ASSETS_DIR) -> StaticSshdBuild | None:
    """The committed build for `arch`, or None when it is missing or a file does not match its SHA256SUMS."""
    if arch not in _ARCHES.values():
        return None
    arch_dir = assets_dir / arch
    try:
        sums = (arch_dir / "SHA256SUMS").read_text()
        expected = {name: digest for digest, name in (line.split() for line in sums.splitlines() if line.strip())}
        files = {name: (arch_dir / name).read_bytes() for name in FILES}
    except (OSError, ValueError):
        return None
    if any(expected.get(name) != hashlib.sha256(data).hexdigest() for name, data in files.items()):
        return None
    return StaticSshdBuild(arch=arch, files=files, sums=sums)


def pin_is_critical(assets_dir: Path = ASSETS_DIR) -> bool:
    """CRITICAL=1 in versions.env: this pin fixes a critical OpenSSH/OpenSSL CVE and goes into running pods too."""
    try:
        lines = (assets_dir / "versions.env").read_text().splitlines()
    except OSError:
        return False
    return any(line.strip() == "CRITICAL=1" for line in lines)


def needs_push(probe: PodProbe, build: StaticSshdBuild | None) -> bool:
    """A pod on an older pinned build: only pods this validator gave the static sshd carry a stamp."""
    return build is not None and bool(probe.stamp) and probe.stamp != build.sums.strip()
