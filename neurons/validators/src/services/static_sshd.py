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
# as root, as /var/lib/lium in executor/src does), not on the host's root, which a host may keep read-only; a
# recreated executor container just gets the next create's upload.
HOST_CACHE_DIR = "/var/lib/lium/static_sshd"
# host_install_command's exit status when the host has no verified copy of the build yet
HOST_CACHE_MISSING = 7
# host_claim_command's exit status when another create holds the build's upload lock
HOST_UPLOAD_BUSY = 8
# an upload takes seconds; a lock this old was left by a create killed mid-upload
HOST_LOCK_STALE_MIN = 15
HOST_LOCK_WAIT_S = 120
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
ENVIRONMENT_SCRIPT = (
    f"if [ -f {IN_CONTAINER_DIR}/SHA256SUMS ]; then "
    "mkdir -p /root/.ssh && tee -a /etc/environment >> /root/.ssh/environment; "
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

    def host_install_command(self, container_name: str) -> str:
        """One host command that runs copy_steps() into the container from the host's copy of this build: the same
        in-container staging, hash checks and install, with stdin read on the host. Exits HOST_CACHE_MISSING when
        the host's copy is absent or does not match its SHA256SUMS (upload it with host_upload_steps), 1 when a
        copy step fails."""
        lines = [f"d={shlex.quote(self.host_dir)}",
                 f'(cd "$d" && sha256sum -c SHA256SUMS) >/dev/null 2>&1 || exit {HOST_CACHE_MISSING}']
        for argv, _ in self.copy_steps():
            source = argv[5] if argv[2] == COPY_SCRIPT else "SHA256SUMS"
            # as root like the streamed copy's execs (DAH-2534): an image USER cannot create IN_CONTAINER_DIR
            lines.append(
                f'/usr/bin/docker exec -u 0 -i {shlex.quote(container_name)} {shlex.join(argv)} < "$d/{source}" || exit 1'
            )
        return "\n".join(lines)

    def host_staging_dir(self, token: str) -> str:
        return f"{self.host_dir}.up-{token}"

    def host_claim_command(self, token: str) -> str:
        """Takes the build's upload lock (an atomic mkdir), so one create uploads and the others wait for its copy.
        Exits 0 when taken, HOST_UPLOAD_BUSY when another create holds it or the cache dir cannot be made. A lock
        older than HOST_LOCK_STALE_MIN is one whose holder died mid-upload; it is taken over."""
        lock = shlex.quote(f"{self.host_dir}.lock")
        return (
            f"find {lock} -maxdepth 0 -mmin +{HOST_LOCK_STALE_MIN} -exec rm -rf {{}} + 2>/dev/null; "
            f"mkdir -p {shlex.quote(HOST_CACHE_DIR)} 2>/dev/null && mkdir {lock} 2>/dev/null "
            f"&& echo {shlex.quote(token)} > {lock}/owner || exit {HOST_UPLOAD_BUSY}"
        )

    def host_wait_command(self) -> str:
        """Returns once no create holds the build's upload lock, or after HOST_LOCK_WAIT_S."""
        lock = shlex.quote(f"{self.host_dir}.lock")
        return f"i=0; while [ -d {lock} ] && [ $i -lt {HOST_LOCK_WAIT_S} ]; do sleep 1; i=$((i+1)); done"

    def host_release_command(self, token: str) -> str:
        """Drops the upload lock if this create still holds it (a stale takeover may have replaced it)."""
        lock = shlex.quote(f"{self.host_dir}.lock")
        return f'[ "$(cat {lock}/owner 2>/dev/null)" = {shlex.quote(token)} ] && rm -rf {lock}; true'

    def host_discard_command(self, token: str) -> str:
        """Removes this upload's own staging dir, left when host_upload_steps stopped before its rename."""
        return f"rm -rf {shlex.quote(self.host_staging_dir(token))}"

    def host_upload_steps(self, token: str) -> list[tuple[str, bytes | None]]:
        """(command, stdin) that put this build on the host once: each file into a private staging dir, then a check
        of the whole set against SHA256SUMS before the dir is renamed into place. A host that already holds a good
        copy (another create got there first) keeps it."""
        d = shlex.quote(self.host_dir)
        t = shlex.quote(self.host_staging_dir(token))
        steps: list[tuple[str, bytes | None]] = [(f"rm -rf {t} && mkdir -p {t}", None)]
        steps += [(f"cat > {t}/{name}", data) for name, data in self.files.items()]
        steps.append((f"cat > {t}/SHA256SUMS", self.sums.encode()))
        steps.append((
            f"set -e; cd {t}; sha256sum -c SHA256SUMS >/dev/null; chmod 755 {' '.join(FILES)}; cd /; "
            f'if (cd {d} && sha256sum -c SHA256SUMS) >/dev/null 2>&1; then rm -rf {t}; exit 0; fi; '
            f"rm -rf {d}; mv -T {t} {d}",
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
