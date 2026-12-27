"""Smoke test of the static sshd, the way the validator installs it, in an image without sshd.

Usage: static_sshd_smoke.py ASSETS_DIR ARCH IMAGE  (ASSETS_DIR/ARCH holds a build and its SHA256SUMS)

Copies the build in with the validator's own exec steps (services/static_sshd.py), runs sshd_bootstrap.sh with
--static-dir, then checks: key login works (also for a locked root and with a /root of another user), password login
is refused, sftp works, the renter's environment reaches a session. Then it plays a CRITICAL push onto the running pod
(older stamp, copy again marked pending, reload, clear) and checks that login still works.
"""

import subprocess
import sys
import tempfile
import time
from pathlib import Path

VALIDATOR_SRC = Path(__file__).resolve().parents[2] / "neurons" / "validators" / "src"
sys.path.insert(0, str(VALIDATOR_SRC))
from services import static_sshd  # noqa: E402

BOOTSTRAP = VALIDATOR_SRC / "services" / "assets" / "sshd_bootstrap.sh"
NAME = "lium-static-sshd-smoke"


def sh(*argv, input=None, check=True):
    res = subprocess.run(argv, input=input, capture_output=True, timeout=300)
    if check and res.returncode != 0:
        sys.exit(f"{argv[:6]} exited {res.returncode}: {res.stdout.decode()} {res.stderr.decode()}")
    return res


def in_pod(*argv, input=None, check=True):
    return sh("docker", "exec", "-i", "-u", "0", NAME, *argv, input=input, check=check)


def copy(build, **kwargs):
    for argv, data in build.copy_steps(**kwargs):
        in_pod(*argv, input=data)


def ssh_args(key, port, *extra):
    return ("ssh", "-p", port, "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", *extra, "root@localhost")


def key_login(key, port):
    for _ in range(20):
        res = sh(*ssh_args(key, port, "-i", key, "-o", "IdentitiesOnly=yes"), "echo key-login-ok", check=False)
        if res.stdout.strip() == b"key-login-ok":
            return
        time.sleep(1)
    sys.exit(f"key login failed: {res.stderr.decode()}")


def main(assets_dir, arch, image):
    build = static_sshd.load_build.__wrapped__(arch, Path(assets_dir))
    if build is None:
        sys.exit(f"{assets_dir}/{arch}: missing, or a file does not match SHA256SUMS")
    sh("docker", "rm", "-f", NAME, check=False)
    sh("docker", "run", "-d", "--name", NAME, "-p", "22", image, "sleep", "infinity")
    try:
        probe = static_sshd.parse_probe(in_pod("sh", "-c", static_sshd.PROBE_SCRIPT).stdout.decode())
        assert probe.arch == arch and not probe.image_sshd and not probe.stamp, probe
        copy(build)
        in_pod("sh", "-c", "cat > /tmp/lium-ssh-bootstrap.sh", input=BOOTSTRAP.read_bytes())
        boot = in_pod("sh", "/tmp/lium-ssh-bootstrap.sh", "--static-dir", static_sshd.IN_CONTAINER_DIR, check=False)
        print(boot.stdout.decode(), boot.stderr.decode())
        assert boot.returncode == 0, "bootstrap failed"

        tmp = Path(tempfile.mkdtemp())
        key = str(tmp / "key")
        sh("ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", key)
        in_pod("sh", "-c", "cat > /root/.ssh/authorized_keys && chmod 600 /root/.ssh/authorized_keys",
               input=Path(key + ".pub").read_bytes())
        port = sh("docker", "port", NAME, "22").stdout.decode().splitlines()[0].rsplit(":", 1)[1]

        key_login(key, port)
        # a locked root (`passwd -l`, shadow field "!") still logs in with its key, as under an image's own sshd
        in_pod("sh", "-c", "sed -i 's/^root:[^:]*:/root:!:/' /etc/shadow && grep -q '^root:!:' /etc/shadow")
        key_login(key, port)
        # an image whose own user owns /root (nvidia/isaac-lab) still lets root in, the login every pod shows
        in_pod("sh", "-c", "chown 1000:1000 /root /root/.ssh")
        key_login(key, port)
        # a command sent with no login shell finds the image's own tools (python, pip, node in /usr/local)
        path = sh(*ssh_args(key, port, "-i", key, "-o", "IdentitiesOnly=yes"), "echo $PATH").stdout.decode()
        path = path.strip().split(":")
        assert "/usr/local/bin" in path and "/usr/local/sbin" in path, path
        pw = sh(*ssh_args(key, port, "-o", "PubkeyAuthentication=no",
                          "-o", "PreferredAuthentications=password,keyboard-interactive"), "true", check=False)
        assert pw.returncode != 0 and b"Permission denied (publickey)" in pw.stderr, pw.stderr
        sftp = sh("sftp", "-b", "-", "-P", port, "-i", key, "-o", "StrictHostKeyChecking=no",
                  "-o", "UserKnownHostsFile=/dev/null", "root@localhost", input=b"ls /opt/lium/ssh\n")
        assert b"sshd-session" in sftp.stdout, sftp.stdout
        # the renter's environment, written the validator's way after the bootstrap, reaches an SSH session
        in_pod("env", "PATH=/opt/conda/bin:/usr/sbin:/usr/bin:/sbin:/bin", "sh", "-c", static_sshd.ENVIRONMENT_SCRIPT,
               input=b"LIUM_SMOKE_ENV=from-rent\n")
        env = sh(*ssh_args(key, port, "-i", key, "-o", "IdentitiesOnly=yes"), "echo $LIUM_SMOKE_ENV")
        assert env.stdout.strip() == b"from-rent", env.stdout
        # and so does the image's PATH (pytorch/pytorch: python in /opt/conda/bin), also in a login shell
        for command in ("echo $PATH", "sh -lc 'echo $PATH'"):
            path = sh(*ssh_args(key, port, "-i", key, "-o", "IdentitiesOnly=yes"), command).stdout
            assert path.startswith(b"/opt/conda/bin:"), (command, path)

        # a CRITICAL pin reaching a running pod: an older stamp, the copy over the running binaries, the reload
        in_pod("sh", "-c", f"echo old > {static_sshd.IN_CONTAINER_DIR}/SHA256SUMS")
        probe = static_sshd.parse_probe(in_pod("sh", "-c", static_sshd.PROBE_SCRIPT).stdout.decode())
        assert static_sshd.needs_push(probe, build), probe
        copy(build, reload_pending=True)
        reload = in_pod("sh", "-c", static_sshd.RELOAD_SCRIPT)
        assert reload.stdout.strip() == b"reloaded", reload.stdout
        in_pod("sh", "-c", static_sshd.CLEAR_PENDING_SCRIPT, "lium-static-sshd", static_sshd.IN_CONTAINER_DIR)
        time.sleep(2)
        key_login(key, port)
        probe = static_sshd.parse_probe(in_pod("sh", "-c", static_sshd.PROBE_SCRIPT).stdout.decode())
        assert not static_sshd.needs_push(probe, build), probe
        print(f"{image} {arch}: key login (also locked root), no password, sftp, renter environment, critical push: ok")
    finally:
        sh("docker", "logs", NAME, check=False)
        sh("docker", "rm", "-f", NAME, check=False)


if __name__ == "__main__":
    main(*sys.argv[1:4])
