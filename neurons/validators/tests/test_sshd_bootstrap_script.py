"""DAH-2341 — behavioral tests for sshd_bootstrap.sh's decision flow.

The script is exercised as a real subprocess with a shim PATH (pgrep,
ssh-keygen, sleep, nohup, apt-get) and LIUM_* path overrides, so every branch
of the race-safe flow runs for real without root or a container:

- adopt an already-running sshd (no keygen),
- adopt an sshd that appears during the grace window,
- fall back to own bring-up when the image never starts sshd,
- skip the grace wait entirely when the image ships no sshd binary,
- tolerate losing the sshd start race (bind conflict),
- reload the hardened config when the fallback path adopts an sshd,
- fail (exit 1) only when sshd is genuinely not serving,
- require a :22 listener for success, not just a process,
- proceed after the shared setup-lock times out.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import shutil
import signal
import stat
import subprocess
import time
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parent.parent / "src" / "services" / "assets" / "sshd_bootstrap.sh"
)

# One LISTEN row on 0.0.0.0:22 (0016 hex), plus noise that must not match:
# an ESTABLISHED (01) row on :22 and a LISTEN row on another port.
PROC_TCP_WITH_LISTENER = (
    "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid\n"
    "   0: 00000000:0016 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0\n"
    "   1: 0100007F:0016 0100007F:D2A0 01 00000000:00000000 00:00000000 00000000     0\n"
)
PROC_TCP_WITHOUT_LISTENER = (
    "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid\n"
    "   1: 0100007F:0016 0100007F:D2A0 01 00000000:00000000 00:00000000 00000000     0\n"
    "   2: 00000000:1F90 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0\n"
)

PGREP_SHIM = """#!/bin/sh
# sshd is "running" when the state marker exists. An optional countdown file
# makes it appear after N pgrep calls, simulating an image entrypoint that
# starts sshd mid-grace.
if [ -f "$SHIM_STATE/sshd_running" ]; then
    exit 0
fi
if [ -f "$SHIM_STATE/pgrep_countdown" ]; then
    n=$(cat "$SHIM_STATE/pgrep_countdown")
    n=$((n - 1))
    printf '%s\\n' "$n" > "$SHIM_STATE/pgrep_countdown"
    if [ "$n" -le 0 ]; then
        touch "$SHIM_STATE/sshd_running"
        exit 0
    fi
fi
exit 1
"""

SLEEP_SHIM = """#!/bin/sh
# Keep the script's second-granularity loops honest but fast.
exec /bin/sleep 0.01
"""

# is_sshd_running falls through to `ps` when pgrep reports nothing — without
# this shim the host machine's real sshd would leak into every scenario.
PS_SHIM = """#!/bin/sh
if [ -f "$SHIM_STATE/sshd_running" ]; then
    echo "root         1     0  0 00:00 ?        00:00:00 sshd"
fi
exit 0
"""

SSH_KEYGEN_SHIM = """#!/bin/sh
printf '%s\\n' "$*" >> "$SHIM_STATE/keygen_calls"
exit 0
"""

NOHUP_SHIM = """#!/bin/sh
# Record the watchdog spawn without actually starting the loop.
printf '%s\\n' "$*" >> "$SHIM_STATE/nohup_calls"
exit 0
"""

APT_GET_SHIM = """#!/bin/sh
printf '%s\\n' "$*" >> "$SHIM_STATE/apt_calls"
case "$*" in
    *install*)
        cp "$SHIM_STATE/sshd_payload" "$LIUM_SSHD_BIN"
        chmod +x "$LIUM_SSHD_BIN"
        ;;
esac
exit 0
"""

SSHD_STARTS = """#!/bin/sh
touch "$SHIM_STATE/sshd_running"
printf 'started\\n' >> "$SHIM_STATE/sshd_started"
exit 0
"""

# Exits non-zero as if the bind failed, while the concurrent (image) sshd is
# in fact up — the script must treat this as success after re-checking.
SSHD_LOSES_BIND_RACE = """#!/bin/sh
touch "$SHIM_STATE/sshd_running"
printf 'failed\\n' >> "$SHIM_STATE/sshd_started"
exit 1
"""

SSHD_NEVER_SERVES = """#!/bin/sh
printf 'failed\\n' >> "$SHIM_STATE/sshd_started"
exit 1
"""


class BootstrapHarness:
    def __init__(self, tmp_path: Path):
        self.root = tmp_path
        self.shims = tmp_path / "shims"
        self.state = tmp_path / "state"
        self.run_dir = tmp_path / "run"
        self.ssh_dir = tmp_path / "ssh"
        self.shims.mkdir()
        self.state.mkdir()
        self.run_dir.mkdir()

        self.sshd_config = tmp_path / "sshd_config"
        self.sshd_config.write_text("PasswordAuthentication yes\n")

        self.proc_tcp = tmp_path / "proc_tcp"
        self.proc_tcp.write_text(PROC_TCP_WITH_LISTENER)

        self.sshd_bin = self.state / "sshd"
        self.nvidia_lib_dir = tmp_path / "lib"
        self.nvidia_lib_dir.mkdir()
        self.vulkan_icd_dir = tmp_path / "icd.d"
        self.egl_vendor_dir = tmp_path / "egl_vendor.d"
        self.apt_etc = tmp_path / "apt"
        (self.apt_etc / "sources.list.d").mkdir(parents=True)

        for name, body in (
            ("pgrep", PGREP_SHIM),
            ("ps", PS_SHIM),
            ("sleep", SLEEP_SHIM),
            ("ssh-keygen", SSH_KEYGEN_SHIM),
            ("nohup", NOHUP_SHIM),
            ("apt-get", APT_GET_SHIM),
        ):
            self._write_executable(self.shims / name, body)

    def _write_executable(self, path: Path, body: str) -> None:
        path.write_text(body)
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    def install_sshd_bin(self, body: str) -> None:
        self._write_executable(self.sshd_bin, body)

    def stage_sshd_payload(self, body: str) -> None:
        """Payload `apt-get install` copies onto LIUM_SSHD_BIN."""
        self._write_executable(self.state / "sshd_payload", body)

    def mark_sshd_running(self) -> None:
        (self.state / "sshd_running").touch()

    def set_pgrep_countdown(self, calls: int) -> None:
        (self.state / "pgrep_countdown").write_text(str(calls))

    def keygen_calls(self) -> list[str]:
        path = self.state / "keygen_calls"
        return path.read_text().splitlines() if path.exists() else []

    def apt_calls(self) -> list[str]:
        path = self.state / "apt_calls"
        return path.read_text().splitlines() if path.exists() else []

    def sshd_start_attempts(self) -> list[str]:
        path = self.state / "sshd_started"
        return path.read_text().splitlines() if path.exists() else []

    def watchdog_spawned(self) -> bool:
        # the script starts it in the background, so the marker may come after the script ended
        deadline = time.monotonic() + 5
        while not (marker := self.state / "nohup_calls").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        return marker.exists()

    def run(self, *args: str, verify_secs: int = 2, **extra_env: str) -> subprocess.CompletedProcess:
        env = {
            **os.environ,
            "PATH": f"{self.shims}:{os.environ['PATH']}",
            "SHIM_STATE": str(self.state),
            "LIUM_RUN_DIR": str(self.run_dir),
            "LIUM_SSH_DIR": str(self.ssh_dir),
            "LIUM_SSHD_CONFIG": str(self.sshd_config),
            "LIUM_SSHD_BIN": str(self.sshd_bin),
            "LIUM_PROC_DIR": str(self.state),
            "LIUM_PROC_TCP_FILES": str(self.proc_tcp),
            "LIUM_SSHD_VERIFY_SECS": str(verify_secs),
            "LIUM_SSH_LOCK_TIMEOUT_SECS": "1",
            "LIUM_NVIDIA_LIB_DIRS": str(self.nvidia_lib_dir),
            "LIUM_VULKAN_ICD_DIR": str(self.vulkan_icd_dir),
            "LIUM_EGL_VENDOR_DIR": str(self.egl_vendor_dir),
            "LIUM_APT_ETC": str(self.apt_etc),
            "LIUM_EXTRAS_LOG": str(self.root / "extras.log"),
            "LIUM_SSHD_MODE_FILE": str(self.root / "sshd-mode"),
            **extra_env,
        }
        return subprocess.run(
            ["sh", str(SCRIPT), *args],
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
        )


@pytest.fixture
def harness(tmp_path):
    return BootstrapHarness(tmp_path)


def test_adopts_already_running_sshd_without_touching_host_keys(harness):
    harness.mark_sshd_running()
    harness.install_sshd_bin(SSHD_STARTS)

    result = harness.run("--grace", "5")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "adopting existing daemon" in result.stdout
    assert harness.keygen_calls() == []
    assert harness.sshd_start_attempts() == []
    assert harness.watchdog_spawned()


def test_adopt_path_hardens_config_for_key_only_auth(harness):
    harness.mark_sshd_running()

    result = harness.run()

    assert result.returncode == 0, result.stdout + result.stderr
    hardened = harness.sshd_config.read_text()
    assert "# lium-hardened" in hardened
    assert "# lium-disabled PasswordAuthentication yes" in hardened
    assert "\nPasswordAuthentication no\n" in hardened
    # No sshd pidfile exists in the harness, so the reload is skipped loudly.
    assert "no sshd pidfile to reload" in result.stdout


@pytest.mark.parametrize("args", [(), ("--vulkan-icd-only",)])
@pytest.mark.parametrize("tail", ["", "Match User user\n  X11Forwarding no\n"])
@pytest.mark.parametrize(
    "image_line, included, max_startups",
    [
        ("#MaxStartups 10:30:100", {}, ["60:30:200"]),
        ("# lium-hardened", {}, ["60:30:200"]),
        ("MaxStartups 500", {}, ["500"]),
        ("Include sshd_config.d/*.conf", {"sshd_config.d/image.conf": "MaxStartups 500"}, []),
        # outside sshd_config.d, through a second Include; a file that includes itself does not hang the script
        (
            'include none/* "{root}/image/*.conf" # ours',
            {"image/a.conf": "Include {root}/image/a.conf image/limits", "image/limits": "maxstartups=500"},
            [],
        ),
        ("#Include image/limits", {"image/limits": "MaxStartups 500"}, ["60:30:200"]),
    ],
)
def test_scanners_cannot_fill_the_login_slots(harness, image_line, included, max_startups, tail, args):
    harness.mark_sshd_running()
    harness.sshd_config.write_text(f"{image_line.format(root=harness.root)}\n{tail}")
    for name, text in included.items():
        (harness.root / name).parent.mkdir(exist_ok=True)
        (harness.root / name).write_text(text.format(root=harness.root))

    assert harness.run(*args).returncode == 0
    assert harness.run(*args).returncode == 0

    before_match = harness.sshd_config.read_text().split("Match User")[0].splitlines()
    assert [line.split()[1] for line in before_match if line.startswith("MaxStartups")] == max_startups
    assert before_match.count("LoginGraceTime 30") == 1


def test_adopts_sshd_that_appears_during_grace(harness):
    harness.set_pgrep_countdown(3)
    harness.install_sshd_bin(SSHD_STARTS)

    result = harness.run("--grace", "10")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Waiting up to 10s for image-provided sshd" in result.stdout
    assert "Image-provided sshd came up" in result.stdout
    assert harness.keygen_calls() == []
    assert harness.sshd_start_attempts() == []


def test_fallback_owns_bringup_when_image_never_starts_sshd(harness):
    harness.install_sshd_bin(SSHD_STARTS)

    result = harness.run("--grace", "1")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "falling back to own bring-up" in result.stdout
    assert harness.keygen_calls() == ["-A"]
    assert harness.sshd_start_attempts() == ["started"]
    assert harness.watchdog_spawned()


def test_an_image_sshd_whose_config_is_gone_starts_with_a_key_only_one(harness):
    harness.sshd_config.unlink()
    harness.install_sshd_bin(SSHD_STARTS.replace("touch", f"[ -f '{harness.sshd_config}' ] || exit 1\ntouch", 1))
    pam = harness.sshd_config.with_name("pam_sshd")
    pam.touch()

    result = harness.run("--grace", "0", LIUM_PAM_SSHD=str(pam))

    assert result.returncode == 0, result.stdout + result.stderr
    config = harness.sshd_config.read_text()
    assert config.startswith("Subsystem sftp internal-sftp\n")
    assert "\nPasswordAuthentication no\n" in config
    assert "\nUsePAM yes\n" in config  # without it SSH sessions lose /etc/environment


def test_no_config_is_written_while_the_image_still_installs_its_sshd(harness):
    harness.sshd_config.unlink()
    harness.install_sshd_bin(SSHD_NEVER_SERVES)
    # A slim image can have dpkg unpacking openssh-server without pgrep installed.
    harness._write_executable(harness.shims / "pgrep", "#!/bin/sh\nexit 127\n")
    (harness.state / "1").mkdir()
    (harness.state / "1" / "comm").write_text("dpkg\n")

    harness.run("--grace", "0")

    assert harness.sshd_start_attempts() == ["failed"]
    assert not harness.sshd_config.exists()


def test_no_grace_wait_when_image_ships_no_sshd_binary(harness):
    # LIUM_SSHD_BIN does not exist yet; the apt-get shim "installs" it.
    harness.stage_sshd_payload(SSHD_STARTS)

    result = harness.run()

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Waiting up to" not in result.stdout
    assert any("install" in call for call in harness.apt_calls())
    assert harness.keygen_calls() == ["-A"]
    assert harness.sshd_start_attempts() == ["started"]


def test_apt_install_skips_recommended_packages_and_keeps_terminfo_x11_python3_wget_certs(harness):
    harness.stage_sshd_payload(SSHD_STARTS)

    result = harness.run()

    assert result.returncode == 0, result.stdout + result.stderr
    assert (
        "install -y --no-install-recommends openssh-server ncurses-term xauth python3 wget ca-certificates"
        in harness.apt_calls()
    )


def test_install_runs_under_the_setup_lock(harness):
    """A retried run (one Docker exec retry after a dropped SSH transport) must queue on the
    lock while the first run is inside `apt-get install`, not race it for the dpkg lock."""
    harness.stage_sshd_payload(SSHD_STARTS)
    lock_dir = harness.run_dir / "lium-ssh-setup.lock"
    harness._write_executable(
        harness.shims / "apt-get",
        APT_GET_SHIM.replace(
            "exit 0",
            f'if [ -d "{lock_dir}" ]; then echo held; else echo free; fi '
            '>> "$SHIM_STATE/lock_at_install"\nexit 0',
        ),
    )

    result = harness.run("--grace", "0")

    assert result.returncode == 0, result.stdout + result.stderr
    assert (harness.state / "lock_at_install").read_text().split() == ["held", "held"]
    assert harness.sshd_start_attempts() == ["started"]


def test_grace_zero_skips_waiting_even_with_sshd_binary(harness):
    harness.install_sshd_bin(SSHD_STARTS)

    result = harness.run("--grace", "0")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Waiting up to" not in result.stdout
    assert harness.keygen_calls() == ["-A"]


def test_tolerates_losing_the_sshd_start_race(harness):
    harness.install_sshd_bin(SSHD_LOSES_BIND_RACE)

    result = harness.run("--grace", "1")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "sshd was started concurrently" in result.stdout


@pytest.mark.parametrize("name, reloaded", [("sshd", True), ("renter-app", False)])
def test_fallback_adopt_after_bind_race_reloads_hardened_config(harness, tmp_path, name, reloaded):
    """The adopted (image-started) sshd loaded the pre-hardening config, so the
    fallback path must SIGHUP the master after hardening — not just converge.
    A number left from before a container restart can be another process, which SIGHUP would end."""
    harness.install_sshd_bin(SSHD_LOSES_BIND_RACE)
    program = tmp_path / "processes" / name
    program.parent.mkdir()
    harness._write_executable(program, "#!/bin/sh\nread x\n")
    master = subprocess.Popen([program], stdin=subprocess.PIPE)
    (harness.run_dir / "sshd.pid").write_text(f"{master.pid}\n")

    try:
        result = harness.run("--grace", "1")

        assert result.returncode == 0, result.stdout + result.stderr
        assert "sshd was started concurrently" in result.stdout
        assert (f"Sent SIGHUP to sshd (pid {master.pid})" in result.stdout) is reloaded
        # SIGHUP's default disposition terminates the shell — proof it was delivered.
        assert (master.wait(timeout=5) == -signal.SIGHUP) if reloaded else (master.poll() is None)
    finally:
        if master.poll() is None:
            master.kill()
            master.wait()


def test_fails_when_sshd_never_serves(harness):
    harness.install_sshd_bin(SSHD_NEVER_SERVES)

    result = harness.run("--grace", "1")

    assert result.returncode != 0
    assert "sshd verification failed" in result.stdout
    assert "running=no" in result.stdout


def test_verify_requires_listener_on_port_22_not_just_a_process(harness):
    harness.mark_sshd_running()
    harness.proc_tcp.write_text(PROC_TCP_WITHOUT_LISTENER)

    result = harness.run(verify_secs=1)

    assert result.returncode != 0
    assert "sshd verification failed" in result.stdout
    assert "running=yes" in result.stdout
    assert "listening=no" in result.stdout


def test_lock_timeout_proceeds_instead_of_hanging(harness):
    harness.install_sshd_bin(SSHD_STARTS)
    # Simulate a crashed holder: the lock dir exists and nobody releases it.
    (harness.run_dir / "lium-ssh-setup.lock").mkdir()

    result = harness.run("--grace", "0")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "proceeding without it" in result.stdout
    assert harness.sshd_start_attempts() == ["started"]


def test_registers_the_egl_vulkan_driver_when_the_nvidia_egl_library_is_injected(harness):
    harness.mark_sshd_running()
    (harness.nvidia_lib_dir / "libEGL_nvidia.so.0").touch()

    result = harness.run()

    assert result.returncode == 0, result.stdout + result.stderr
    icd = (harness.vulkan_icd_dir / "nvidia_egl_icd.json").read_text()
    assert '"library_path":"libEGL_nvidia.so.0"' in icd
    # sorted before Mesa's 50_mesa.json: OpenGL without a display ran on the CPU
    assert '"library_path":"libEGL_nvidia.so.0"' in (harness.egl_vendor_dir / "10_nvidia.json").read_text()


def test_leaves_vulkan_alone_without_the_nvidia_egl_library_or_with_an_egl_icd(harness):
    harness.mark_sshd_running()
    harness.run()
    assert not harness.vulkan_icd_dir.exists()
    assert not harness.egl_vendor_dir.exists()

    (harness.nvidia_lib_dir / "libEGL_nvidia.so.0").touch()
    harness.vulkan_icd_dir.mkdir()
    (harness.vulkan_icd_dir / "image_icd.json").write_text('{"ICD":{"library_path":"libEGL_nvidia.so.0"}}')
    harness.egl_vendor_dir.mkdir()
    (harness.egl_vendor_dir / "image_egl.json").write_text('{"ICD":{"library_path":"libEGL_nvidia.so.0"}}')

    result = harness.run()

    assert result.returncode == 0, result.stdout + result.stderr
    assert sorted(p.name for p in harness.vulkan_icd_dir.iterdir()) == ["image_icd.json"]
    assert sorted(p.name for p in harness.egl_vendor_dir.iterdir()) == ["image_egl.json"]


def test_vulkan_icd_only_registers_the_driver_and_starts_no_sshd(harness, tmp_path):
    (harness.nvidia_lib_dir / "libEGL_nvidia.so.0").touch()
    program = tmp_path / "image" / "sshd"  # only a process named sshd gets the SIGHUP
    program.parent.mkdir()
    harness._write_executable(program, "#!/bin/sh\nread x\n")
    master = subprocess.Popen([program], stdin=subprocess.PIPE)
    (harness.run_dir / "sshd.pid").write_text(f"{master.pid}\n")
    harness.sshd_config.write_text("PasswordAuthentication yes\n")

    try:
        result = harness.run("--vulkan-icd-only")
        assert master.wait(timeout=5) == -signal.SIGHUP  # the image's sshd loads the login limits
    finally:
        master.kill()

    assert harness.sshd_config.read_text().startswith("PasswordAuthentication yes\n")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (harness.vulkan_icd_dir / "nvidia_egl_icd.json").exists()
    assert harness.sshd_start_attempts() == []
    # DAH-6042: the image starts sshd once; the watchdog brings it back (spawned in the background)
    assert "Started sshd watchdog" in result.stdout


def test_a_stale_pidfile_naming_another_process_does_not_stop_the_watchdog(harness):
    # /run outlives a container restart; the old number then belongs to something else (here: this test)
    (harness.run_dir / "sshd-watchdog.pid").write_text(f"{os.getpid()}\n")

    result = harness.run("--vulkan-icd-only")

    assert "Started sshd watchdog" in result.stdout


# DAH-6029: records the narrowed sources apt-get was pointed at (the temp dir is gone afterwards)
APT_GET_CAPTURES_SOURCES = """#!/bin/sh
for a in "$@"; do
    case "$a" in
        Dir::Etc::SourceList=*) cat "${a#*=}" >> "$SHIM_STATE/main_list" ;;
        Dir::Etc::SourceParts=*) cat "${a#*=}"/* >> "$SHIM_STATE/main_parts" 2>/dev/null ;;
    esac
done
""" + APT_GET_SHIM.split("\n", 1)[1]

UBUNTU_SOURCES = """Types: deb
URIs: http://archive.ubuntu.com/ubuntu/
Suites: noble noble-updates noble-backports
Components: main restricted universe multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg

Types: deb-src
URIs: http://archive.ubuntu.com/ubuntu/
Suites: noble
Components: main
"""


@pytest.mark.parametrize("awk", ["mawk", "gawk"])
@pytest.mark.parametrize(
    "sources",
    [
        UBUNTU_SOURCES,
        # deb822 multi-line values: the continuation lines belong to the field above
        UBUNTU_SOURCES.replace("Types: deb\n", "Types: deb\n deb-src\n", 1).replace(
            "Components: main restricted universe multiverse", "Components: main\n restricted universe multiverse"
        ),
        UBUNTU_SOURCES.replace("Components: main restricted universe multiverse", "Components: restricted\n main universe"),
        # field names are case-insensitive
        UBUNTU_SOURCES.replace("Types: deb\n", "types: deb\n", 1).replace(
            "Components: main restricted universe multiverse", "COMPONENTS: main restricted universe multiverse"
        ),
        # a comment line inside a multi-line value does not end it
        UBUNTU_SOURCES.replace("Types: deb\n", "Types: deb\n# sources too\n deb-src\n", 1).replace(
            "Components: main restricted universe multiverse", "Components: main\n# the rest\n restricted universe multiverse"
        ),
    ],
)
def test_sshd_install_reads_only_the_main_package_lists(harness, awk, sources):
    if not any(Path(d, awk).exists() for d in os.environ["PATH"].split(":")):
        pytest.skip(f"{awk} not installed")
    os.symlink(next(Path(d, awk) for d in os.environ["PATH"].split(":") if Path(d, awk).exists()), harness.shims / "awk")
    harness.stage_sshd_payload(SSHD_STARTS)
    harness._write_executable(harness.shims / "apt-get", APT_GET_CAPTURES_SOURCES)
    (harness.apt_etc / "sources.list").write_text(
        "# comment main\n"
        "deb http://http.kali.org/kali kali-rolling main contrib non-free non-free-firmware\n"
        "deb-src http://http.kali.org/kali kali-rolling main\n"
    )
    (harness.apt_etc / "sources.list.d" / "cuda.list").write_text(
        "deb [signed-by=/usr/share/keyrings/cuda.gpg] https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/ /\n"
    )
    (harness.apt_etc / "sources.list.d" / "ubuntu.sources").write_text(sources)

    result = harness.run("--grace", "0")

    assert result.returncode == 0, result.stdout + result.stderr
    calls = harness.apt_calls()
    assert len(calls) == 2 and calls[0].startswith("update -o Dir::Etc::SourceList=")
    # update and install both read the narrowed lists: kali main only, no CUDA, no deb-src
    assert (harness.state / "main_list").read_text() == "deb http://http.kali.org/kali kali-rolling main\n" * 2
    parts = (harness.state / "main_parts").read_text()
    assert parts.count("Components: main\n") == 2 and "universe" not in parts and "deb-src" not in parts
    assert "restricted" not in parts and parts.count("Types: deb\n") == 2
    assert "Suites: noble noble-updates noble-backports" in parts and "Signed-By:" in parts
    assert harness.sshd_start_attempts() == ["started"]


def test_failed_main_only_install_falls_back_to_all_sources(harness):
    harness.stage_sshd_payload(SSHD_STARTS)
    (harness.apt_etc / "sources.list").write_text("deb http://deb.debian.org/debian trixie main\n")
    harness._write_executable(
        harness.shims / "apt-get",
        APT_GET_SHIM.replace("case", 'case "$*" in install*SourceList*) exit 100 ;; esac\ncase', 1),
    )

    result = harness.run("--grace", "0")

    assert result.returncode == 0, result.stdout + result.stderr
    calls = harness.apt_calls()
    assert "SourceList" in calls[1] and calls[2:] == [
        "update",
        "install -y --no-install-recommends openssh-server ncurses-term xauth python3 wget ca-certificates",
    ]
    assert "retrying with all of the image's apt sources" in result.stdout


def test_waits_out_the_images_apt_lock_on_the_main_only_install(harness):
    harness.stage_sshd_payload(SSHD_STARTS)
    (harness.apt_etc / "sources.list").write_text("deb http://deb.debian.org/debian trixie main\n")
    # the image's own apt-get holds the lists lock for the first two updates
    lock_twice = (
        'case "$*" in update*) n=$(cat "$SHIM_STATE/locked" 2>/dev/null || echo 0); '
        'if [ "$n" -lt 2 ]; then echo $((n + 1)) > "$SHIM_STATE/locked"; '
        'echo "E: Could not get lock /var/lib/apt/lists/lock. It is held by process 98 (apt-get)" >&2; exit 100; fi ;; esac\ncase'
    )
    harness._write_executable(harness.shims / "apt-get", APT_GET_SHIM.replace("case", lock_twice, 1))

    result = harness.run("--grace", "0")

    assert result.returncode == 0, result.stdout + result.stderr
    calls = harness.apt_calls()
    assert len(calls) == 4 and all("SourceList" in c for c in calls), calls  # 3 updates, 1 install: main only
    assert "retrying with all of the image's apt sources" not in result.stdout


def test_a_non_lock_apt_failure_is_not_retried(harness):
    harness.stage_sshd_payload(SSHD_STARTS)
    (harness.apt_etc / "sources.list").write_text("deb http://deb.debian.org/debian trixie main\n")
    fail = 'case "$*" in update*SourceList*) echo "E: Some index files failed to download" >&2; exit 100 ;; esac\ncase'
    harness._write_executable(harness.shims / "apt-get", APT_GET_SHIM.replace("case", fail, 1))

    result = harness.run("--grace", "0")

    assert result.returncode == 0, result.stdout + result.stderr
    assert [c for c in harness.apt_calls() if "SourceList" in c] and len(harness.apt_calls()) == 3


@pytest.mark.parametrize(
    "failed, falls_back",
    [
        ([("E", "noble-backports")], False),
        ([("E", "noble-updates")], False),  # Ubuntu mirror mid-sync: noble + noble-security still carry openssh's fixes
        ([("E", "noble-updates"), ("W", "noble-backports")], False),
        ([("E", "noble-security")], True),  # the security pocket is the one that must arrive
        ([("E", "noble-updates"), ("W", "noble-security")], True),  # an unreachable security InRelease counts too
        ([("E", "noble")], True),
        # a fatal repository error suppresses the later fetch summaries (the unreachable -security one)
        ([("E", "trixie-updates"), ("RAW", "E: The repository http://deb.debian.org/debian trixie-updates InRelease is not signed.")], True),
    ],
)
def test_a_failed_list_fetch_installs_from_the_lists_that_arrived(harness, failed, falls_back):
    harness.stage_sshd_payload(SSHD_STARTS)
    (harness.apt_etc / "sources.list").write_text("deb http://archive.ubuntu.com/ubuntu noble main\n")
    errs = "".join(
        f"E: Failed to fetch http://archive.ubuntu.com/ubuntu/dists/{s}/main/binary-amd64/Packages.gz"
        "  File has unexpected size (1 != 2). Mirror sync in progress?\n"
        if level == "E"
        else f"{s}\n"
        if level == "RAW"
        else f"W: Failed to fetch http://archive.ubuntu.com/ubuntu/dists/{s}/InRelease  Temporary failure resolving x\n"
        for level, s in failed
    )
    fail = f"case \"$*\" in update*SourceList*) printf '%s' '{errs}' >&2; exit 100 ;; esac\ncase"
    harness._write_executable(harness.shims / "apt-get", APT_GET_SHIM.replace("case", fail, 1))

    result = harness.run("--grace", "0")

    assert result.returncode == 0, result.stdout + result.stderr
    calls = harness.apt_calls()
    if falls_back:
        assert [c.split()[0] for c in calls] == ["update", "update", "install"] and "SourceList" not in calls[2], calls
        assert "retrying with all of the image's apt sources" in result.stdout
    else:
        assert len(calls) == 2 and "install" in calls[1] and "SourceList" in calls[1], calls
        assert "retrying with all of the image's apt sources" not in result.stdout


# DAH-6029: one fixture across the deb822 / one-line grammar, checked against apt's own parser.
GRAMMAR_LIST = """# deb http://commented.example/debian stable main
deb http://http.kali.org/kali kali-rolling main contrib non-free
deb-src http://http.kali.org/kali kali-rolling main
deb [arch=amd64 signed-by=/etc/apt/keyrings/x.gpg] https://ppa.example/ubuntu noble main
"""
GRAMMAR_FLAT = "deb [signed-by=/usr/share/keyrings/cuda.gpg] https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/ /\n"
GRAMMAR_SOURCES = """## a comment paragraph before the first stanza

types: deb deb-src
URIs: http://archive.ubuntu.com/ubuntu/
Suites: noble noble-updates
# a comment inside the stanza
COMPONENTS: restricted
 main
# a comment between continuation lines
 universe
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg

Types: deb
URIs: http://security.ubuntu.com/ubuntu/
suites: noble-security
components: main universe
signed-by: /usr/share/keyrings/ubuntu-archive-keyring.gpg

Types: deb
URIs: http://disabled.example/
Suites: s
Components: main
Enabled: no

Types: deb
URIs: http://universe-only.example/
Suites: s
Components: universe multiverse
"""


def _apt_targets(source_list: Path, parts: Path, lists: Path) -> set[str]:
    out = subprocess.run(
        [
            "apt-get", "indextargets", "--no-release-info",
            "-o", f"Dir::Etc::SourceList={source_list}", "-o", f"Dir::Etc::SourceParts={parts}",
            "-o", f"Dir::State::Lists={lists}",
            "--format", "$(TARGET_OF) $(REPO_URI) $(RELEASE) $(COMPONENT) $(IDENTIFIER)",
        ],
        capture_output=True, text=True, check=True,
    ).stdout
    return {line for line in out.splitlines() if line.strip()}


@pytest.mark.parametrize("awk", ["mawk", "gawk"])
def test_main_only_sources_match_apts_own_parse(tmp_path, awk):
    awk_bin = next((Path(d, awk) for d in os.environ["PATH"].split(":") if Path(d, awk).exists()), None)
    if awk_bin is None or not any(Path(d, "apt-get").exists() for d in os.environ["PATH"].split(":")):
        pytest.skip(f"needs {awk} and apt-get")
    etc = tmp_path / "etc"
    (etc / "sources.list.d").mkdir(parents=True)
    (etc / "sources.list").write_text(GRAMMAR_LIST)
    (etc / "sources.list.d" / "cuda.list").write_text(GRAMMAR_FLAT)
    (etc / "sources.list.d" / "ubuntu.sources").write_text(GRAMMAR_SOURCES)
    shims = tmp_path / "shims"
    shims.mkdir()
    os.symlink(awk_bin, shims / "awk")
    script = SCRIPT.read_text()
    func = script[script.index("apt_main_only_dir() {"):]
    func = func[: func.index("\n}\n") + 3]
    narrowed = Path(
        subprocess.run(
            ["sh", "-c", f'APT_ETC="$1"\n{func}apt_main_only_dir', "sh", str(etc)],
            capture_output=True, text=True, check=True,
            env={**os.environ, "PATH": f"{shims}:{os.environ['PATH']}"},
        ).stdout.strip()
    )

    original = _apt_targets(etc / "sources.list", etc / "sources.list.d", tmp_path / "l1")
    wanted = {t for t in original if t.startswith("deb ") and t.split()[3] == "main"}
    got = _apt_targets(narrowed / "sources.list", narrowed / "parts", tmp_path / "l2")

    assert wanted and got == wanted
    # the kept stanzas keep their own keys
    parts = "".join(p.read_text() for p in (narrowed / "parts").iterdir())
    assert parts.count("Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg") == 1
    assert parts.count("signed-by: /usr/share/keyrings/ubuntu-archive-keyring.gpg") == 1
    assert "signed-by=/etc/apt/keyrings/x.gpg" in (narrowed / "sources.list").read_text()


# DAH-6042: the pod heals its own SSH. A started sshd brings the :22 listener back.
SSHD_STARTS_LISTENING = """#!/bin/sh
touch "$SHIM_STATE/sshd_running"
cp "$SHIM_STATE/listening" "$LIUM_PROC_TCP_FILES"
printf 'started\\n' >> "$SHIM_STATE/sshd_started"
exit 0
"""


def _watchdog_harness(harness, *, running: bool, listening: bool):
    harness.install_sshd_bin(SSHD_STARTS_LISTENING)
    (harness.state / "listening").write_text(PROC_TCP_WITH_LISTENER)
    if running:
        harness.mark_sshd_running()
    harness.proc_tcp.write_text(PROC_TCP_WITH_LISTENER if listening else PROC_TCP_WITHOUT_LISTENER)


def test_watchdog_leaves_a_serving_sshd_alone(harness):
    _watchdog_harness(harness, running=True, listening=True)

    result = harness.run("--watchdog-loop", LIUM_WATCHDOG_PASSES="2")

    assert result.returncode == 0, result.stdout + result.stderr
    assert harness.sshd_start_attempts() == []


def test_watchdog_restarts_sshd_when_nothing_listens_on_22_though_an_sshd_process_is_left(harness):
    # a session process left behind, or a killed sshd that a non-reaping PID 1 (sleep infinity) keeps as a
    # zombie, is named sshd too; the listener is what the renter needs
    _watchdog_harness(harness, running=True, listening=False)

    result = harness.run("--watchdog-loop", LIUM_WATCHDOG_PASSES="2")

    assert result.returncode == 0, result.stdout + result.stderr
    assert harness.sshd_start_attempts() == ["started"]
    assert "Watchdog restarted sshd" in result.stdout


def test_watchdog_restarts_a_dead_sshd(harness):
    _watchdog_harness(harness, running=False, listening=False)

    result = harness.run("--watchdog-loop", LIUM_WATCHDOG_PASSES="1")

    assert result.returncode == 0, result.stdout + result.stderr
    assert harness.sshd_start_attempts() == ["started"]


def test_a_failed_step_never_ends_the_watchdog(harness):
    _watchdog_harness(harness, running=False, listening=False)
    harness.install_sshd_bin(SSHD_NEVER_SERVES)
    harness._write_executable(harness.shims / "ssh-keygen", "#!/bin/sh\nexit 1\n")

    result = harness.run("--watchdog-loop", LIUM_WATCHDOG_PASSES="3")

    # under the script's `set -e` the failed keygen used to end the loop on its first pass
    assert result.returncode == 0, result.stdout + result.stderr
    assert harness.sshd_start_attempts() == ["failed"] * 3


# the pinned static OpenSSH the validator copied in. The shims record their arguments.
STATIC_SSHD = """#!/bin/sh
touch "$SHIM_STATE/sshd_running"
printf '%s\\n' "$*" >> "$SHIM_STATE/static_sshd_started"
exit 0
"""
STATIC_KEYGEN = """#!/bin/sh
printf '%s\\n' "$*" >> "$SHIM_STATE/static_keygen_calls"
exit 0
"""


def _static(harness, *, files=("sshd", "sshd-session", "sshd-auth", "ssh-keygen", "sftp-server")) -> tuple[Path, dict]:
    static_dir = harness.root / "opt-lium-ssh"
    static_dir.mkdir()
    sums = []
    for name in files:
        body = STATIC_SSHD if name == "sshd" else STATIC_KEYGEN if name == "ssh-keygen" else "#!/bin/sh\n"
        harness._write_executable(static_dir / name, body)
        sums.append(f"{hashlib.sha256(body.encode()).hexdigest()}  {name}\n")
    # the stamp the validator writes last
    (static_dir / "SHA256SUMS").write_text("".join(sums))
    passwd = harness.root / "passwd"
    passwd.write_text("root:x:0:0:root:/root:/bin/sh\nmessagebus:x:74:74::/:/bin/false\n")
    env = {
        "LIUM_PASSWD_FILE": str(passwd),
        "LIUM_PRIVSEP_DIR": str(harness.root / "empty"),
        "LIUM_SSH_HOST_KEY_DIR": str(harness.root / "etc-ssh"),
    }
    return static_dir, env


def _lines(path: Path) -> list[str]:
    return path.read_text().splitlines() if path.exists() else []


def test_an_image_without_sshd_gets_the_pinned_build_and_no_package_manager(harness):
    static_dir, env = _static(harness)

    result = harness.run("--static-dir", str(static_dir), **env)

    assert result.returncode == 0, result.stdout + result.stderr
    assert harness.apt_calls() == []
    assert harness.keygen_calls() == []
    assert _lines(harness.state / "static_keygen_calls") == ["-A"]
    assert _lines(harness.state / "static_sshd_started") == [f"-f {static_dir}/sshd_config"]
    config = (static_dir / "sshd_config").read_text()
    for line in ("AuthenticationMethods publickey", "PasswordAuthentication no", "KbdInteractiveAuthentication no",
                 "LoginGraceTime 30", "MaxStartups 60:30:200",
                 f"Subsystem sftp {static_dir}/sftp-server", f"PidFile {harness.run_dir}/sshd.pid",
                 "PermitUserEnvironment yes"):
        assert f"\n{line}\n" in config
    # the privilege separation user, at the first uid the image does not use
    assert "sshd:x:75:65534:" in (harness.root / "passwd").read_text()
    assert (harness.root / "empty").is_dir()
    # the watchdog restarts the same build
    assert f"--watchdog-loop --static-dir {static_dir}" in (harness.state / "nohup_calls").read_text()


def test_a_rerun_with_no_arguments_after_a_pod_restart_starts_the_same_pinned_build(harness):
    # the executor's restart recovery runs the script with no arguments; it must not fall back to the mirrors
    static_dir, env = _static(harness)
    assert harness.run("--static-dir", str(static_dir), **env).returncode == 0
    (harness.state / "sshd_running").unlink()  # the restart ended sshd
    (harness.state / "static_sshd_started").unlink()

    result = harness.run("--grace", "0", **env)

    assert result.returncode == 0, result.stdout + result.stderr
    assert harness.apt_calls() == []
    assert harness.sshd_start_attempts() == []
    assert _lines(harness.state / "static_sshd_started") == [f"-f {static_dir}/sshd_config"]


@pytest.mark.parametrize("files", [("sshd",), ("sshd", "sshd-session", "ssh-keygen")])
def test_a_missing_pinned_build_fails_without_falling_back_to_the_mirrors(harness, files):
    static_dir, env = _static(harness, files=files)

    result = harness.run("--static-dir", str(static_dir), **env)

    assert result.returncode != 0
    assert "The pinned sshd is missing" in result.stdout
    assert harness.apt_calls() == []


@pytest.mark.parametrize("stale", ["sshd-session", "SHA256SUMS"])
def test_a_mixed_or_unstamped_pinned_build_never_starts_and_never_falls_back_to_the_mirrors(harness, stale):
    static_dir, env = _static(harness)
    if stale == "SHA256SUMS":
        (static_dir / "SHA256SUMS").unlink()
    else:
        # a failed copy left one file of another build next to the stamp
        harness._write_executable(static_dir / stale, "#!/bin/sh\n# older build\n")

    result = harness.run("--static-dir", str(static_dir), **env)

    assert result.returncode != 0
    assert "does not match its SHA256SUMS" in result.stdout
    assert not (harness.state / "static_sshd_started").exists()
    assert harness.apt_calls() == []


def test_an_image_with_its_own_sshd_keeps_it_when_given_the_pinned_build(harness):
    harness.install_sshd_bin(SSHD_STARTS)
    static_dir, env = _static(harness)

    result = harness.run("--grace", "0", "--static-dir", str(static_dir), **env)

    assert result.returncode == 0, result.stdout + result.stderr
    assert harness.sshd_start_attempts() == ["started"]
    assert not (harness.state / "static_sshd_started").exists()
    assert not (static_dir / "sshd_config").exists()
    assert "sshd:" not in (harness.root / "passwd").read_text()


def test_the_optional_tools_install_is_spawned_after_the_pinned_sshd_serves(harness):
    static_dir, env = _static(harness)

    result = harness.run("--static-dir", str(static_dir), **env)

    assert result.returncode == 0, result.stdout + result.stderr
    # spawned in the background (the nohup shim only records it, and may record after the script exits)
    deadline = time.monotonic() + 10
    while not any(c.endswith("--install-extras") for c in _lines(harness.state / "nohup_calls")):
        assert time.monotonic() < deadline, result.stdout
        time.sleep(0.05)
    # after the verified start
    assert result.stdout.index("Installing optional tools in the background") > result.stdout.index("Started sshd watchdog")
    assert harness.apt_calls() == []


def test_no_optional_tools_install_when_the_image_brings_its_own_sshd(harness):
    harness.install_sshd_bin(SSHD_STARTS)
    static_dir, env = _static(harness)

    result = harness.run("--grace", "0", "--static-dir", str(static_dir), **env)

    assert result.returncode == 0, result.stdout + result.stderr
    assert not any("--install-extras" in c for c in _lines(harness.state / "nohup_calls"))


def test_a_hanging_optional_tools_install_never_delays_the_bootstrap(harness):
    static_dir, env = _static(harness)
    # nohup runs the extras install for real; apt-get hangs as on a dead mirror
    harness._write_executable(
        harness.shims / "nohup",
        'case "$*" in *--install-extras*) exec "$@" ;; esac\n' + NOHUP_SHIM.split("\n", 1)[1],
    )
    harness._write_executable(harness.shims / "apt-get", "#!/bin/sh\nexec /bin/sleep 30\n")
    start = time.monotonic()

    result = harness.run("--static-dir", str(static_dir), **env)

    assert result.returncode == 0, result.stdout + result.stderr
    assert time.monotonic() - start < 15


@pytest.mark.parametrize("apt_exit, outcome", [(0, "Optional tools installed"), (100, "Optional tools not installed")])
def test_the_optional_tools_install_never_fails(harness, apt_exit, outcome):
    harness._write_executable(
        harness.shims / "apt-get",
        f'#!/bin/sh\nprintf \'%s\\n\' "$*" >> "$SHIM_STATE/apt_calls"\ncase "$1" in install) exit {apt_exit} ;; esac\n',
    )

    result = harness.run("--install-extras")

    assert result.returncode == 0, result.stdout + result.stderr
    assert outcome in result.stdout
    assert any(c.startswith("install -y --no-install-recommends python3 wget ca-certificates openssh-client")
               for c in harness.apt_calls())
    # only a finished install stops the watchdog from running it again
    assert (harness.run_dir / "lium-extras.done").exists() is (apt_exit == 0)


@pytest.mark.skipif(shutil.which("flock") is None, reason="needs util-linux flock")
@pytest.mark.parametrize("held", [False, True])
def test_the_optional_tools_install_waits_for_the_pods_other_apt_install(harness, held):
    # run_jupyter.sh holds this lock across its own update and install
    with open(harness.run_dir / "lium-apt.lock", "a") as lock:
        if held:
            fcntl.flock(lock, fcntl.LOCK_EX)

        result = harness.run("--install-extras", LIUM_APT_LOCK_WAIT_TRIES="0")

    assert result.returncode == 0, result.stdout + result.stderr
    assert (harness.apt_calls() == []) is held
    assert ("Optional tools not installed" in result.stdout) is held


@pytest.mark.parametrize("done", [False, True])
def test_the_watchdog_reruns_an_unfinished_optional_tools_install(harness, done):
    # a mirror that was down at the bootstrap must not leave python3 missing for the whole rental
    static_dir, env = _static(harness)
    harness.proc_tcp.write_text(PROC_TCP_WITH_LISTENER)
    harness.mark_sshd_running()
    if done:
        (harness.run_dir / "lium-extras.done").touch()

    result = harness.run("--watchdog-loop", "--static-dir", str(static_dir), LIUM_WATCHDOG_PASSES="1", **env)

    assert result.returncode == 0, result.stdout + result.stderr
    assert ("Installing optional tools in the background" in result.stdout) is not done


def test_watchdog_restarts_the_pinned_build(harness):
    static_dir, env = _static(harness)
    harness.proc_tcp.write_text(PROC_TCP_WITHOUT_LISTENER)

    result = harness.run("--watchdog-loop", "--static-dir", str(static_dir), LIUM_WATCHDOG_PASSES="1", **env)

    assert result.returncode == 0, result.stdout + result.stderr
    assert _lines(harness.state / "static_sshd_started") == [f"-f {static_dir}/sshd_config"]
    assert harness.apt_calls() == []
