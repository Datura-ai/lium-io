"""The pinned static OpenSSH a rented pod gets when its image has no sshd.

The binaries are built by .github/workflows/static-sshd.yml from assets/static_sshd/versions.env and committed per
architecture with their SHA256SUMS. A pod that runs them carries that SHA256SUMS as its stamp, so the validator can
tell which build a pod runs: a create or restart copies the current pin, and a pin marked CRITICAL=1 is also pushed
into running pods (StaticSshdPushCheck).
"""

from __future__ import annotations

import functools
import hashlib
from dataclasses import dataclass
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent / "assets" / "static_sshd"
IN_CONTAINER_DIR = "/opt/lium/ssh"
FILES = ("sshd", "sshd-session", "sshd-auth", "sftp-server", "ssh-keygen")
_ARCHES = {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64"}

# arch, whether the image brings its own sshd (the bootstrap's get_sshd_binary), then the stamp of the build it runs
PROBE_SCRIPT = (
    'echo "arch=$(uname -m 2>/dev/null)"; '
    "if [ -x /usr/sbin/sshd ] || command -v sshd >/dev/null 2>&1; then echo image_sshd=1; else echo image_sshd=0; fi; "
    f"cat {IN_CONTAINER_DIR}/SHA256SUMS 2>/dev/null || true"
)
# one file from stdin: checked, then moved into place (a running sshd keeps its old inode). Only a matching sha256
# installs it: an image with no sha256sum (coreutils, busybox) is refused, never trusted on a weaker check.
COPY_SCRIPT = (
    'set -eu; d="$1"; n="$2"; h="$3"; mkdir -p "$d"; cat > "$d/$n.new"; '
    'set -- $(sha256sum "$d/$n.new" 2>/dev/null) ""; '
    'if [ "$1" != "$h" ]; then rm -f "$d/$n.new"; exit 1; fi; '
    'chmod 755 "$d/$n.new"; mv -f "$d/$n.new" "$d/$n"'
)
# written last: a pod's stamp only names a build whose every file is in place
STAMP_SCRIPT = 'set -eu; cat > "$1/SHA256SUMS.new"; mv -f "$1/SHA256SUMS.new" "$1/SHA256SUMS"'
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
# bootstrap's fallback and every watchdog restart). A push holds it from its first copy to its stamp, so the pod never
# starts sshd from a half-copied build, nor between the reload and the stamp (new files under the old stamp, which the
# bootstrap's static_sshd_ready refuses). It waits up to $2 seconds for the bootstrap; a lock older than $3 seconds was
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

    def copy_steps(self) -> list[tuple[tuple[str, ...], bytes]]:
        """(argv, stdin) for each in-container exec that installs this build; the stamp goes last."""
        steps = [
            (
                ("sh", "-c", COPY_SCRIPT, "lium-static-sshd", IN_CONTAINER_DIR, name, hashlib.sha256(data).hexdigest()),
                data,
            )
            for name, data in self.files.items()
        ]
        steps.append((("sh", "-c", STAMP_SCRIPT, "lium-static-sshd", IN_CONTAINER_DIR), self.sums.encode()))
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
