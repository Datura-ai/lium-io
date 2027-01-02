"""DAH-3319: the preflight in nvidia_docker_sysbox_setup.sh — one PASS / FIX line per host
requirement with the command that fixes it, run before anything is installed and standalone as
`--check` (ticket-0309: a provider reinstalled sysbox three times; the cause was a host setting
nobody had checked).

Same harness as test_sysbox_setup_apt_repo.py: the script is run under bash with stub commands
on PATH and the files it reads (/proc/modules, /etc/os-release, /etc/docker/daemon.json, ...)
under a fixture SYSBOX_SETUP_HOST_ROOT. The check functions are sourced with SYSBOX_SETUP_LIB=1.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import NamedTuple

import pytest

ANSI = re.compile(r"\x1b\[[0-9;]*m")

SCRIPT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "nvidia_docker_sysbox_setup.sh"))

# the real tools the check functions call, so PATH can be built without the host's jq
REAL_TOOLS = ["bash", "grep", "sed", "awk", "head", "tail", "cut", "ls", "dirname", "cat", "seq", "rm", "mkdir", "mv"]

STUBS = {
    "id": '#!/bin/bash\necho "${STUB_UID:-0}"\n',
    "uname": textwrap.dedent(
        """\
        #!/bin/bash
        case "$1" in -r) echo "${STUB_KERNEL:-6.8.0-45-generic}" ;; -m) echo "${STUB_ARCH:-x86_64}" ;; esac
        """
    ),
    # The vloopback plugin and its volumes are state in $SYSBOX_SETUP_HOST_ROOT/.stub-docker: `plugin` holds
    # "<enabled> <DATA_DIR>" (seeded once from STUB_VLOOPBACK: ok / absent / relative / disabled), `calls` every
    # docker command line, `volumes` / `removed` the volumes created and removed. Mountpoints are <MOUNT_DIR>/<name>
    # as upstream builds them; STUB_RELATIVE_MOUNTPOINT forces a malformed one.
    "docker": textwrap.dedent(
        """\
        #!/bin/bash
        [ -z "${STUB_NO_DOCKER_DAEMON:-}" ] || { echo "Cannot connect to the Docker daemon" >&2; exit 1; }
        st="$SYSBOX_SETUP_HOST_ROOT/.stub-docker"
        echo "$*" >> "$st/calls"
        root="${STUB_DOCKER_ROOT:-$SYSBOX_SETUP_HOST_ROOT/var/lib/docker}"
        if [ ! -e "$st/seeded" ]; then
            : > "$st/seeded"
            case "${STUB_VLOOPBACK:-ok}" in
                ok) echo "true $root/loopback" > "$st/plugin" ;;
                relative) echo "true loopback" > "$st/plugin" ;;
                disabled) echo "false $root/loopback" > "$st/plugin" ;;
            esac
        fi
        [ -f "$st/plugin" ] && read -r enabled data_dir < "$st/plugin"
        case "$1 $2" in
            "version --format") echo "${STUB_DOCKER_VERSION:-28.5.2}" ;;
            "ps ") exit 0 ;;
            "ps --format") [ -z "${STUB_RUNNING:-}" ] || echo "$STUB_RUNNING" ;;   # install mode's running-container sort
            "ps -a")   # every container, stopped ones too
                [ -z "${STUB_PS_A_HANGS:-}" ] || exit 124
                if [ "$3" = --format ]; then
                    [ -z "${STUB_ALL_CONTAINERS:-}" ] && exit 0
                    case "$4" in *.ID*) echo -e "$STUB_ALL_CONTAINERS" ;; *) echo -e "$STUB_ALL_CONTAINERS" | awk '{print $2}' ;; esac
                    exit 0
                fi
                echo "${STUB_STOPPED_POD:-}"
                [ "$4" != name=pod_ ] || [ -z "${STUB_PODS:-}" ] || echo "$STUB_PODS" ;;
            "ps --filter")
                case "$3" in
                    name=pod_) [ -z "${STUB_PODS:-}" ] || echo "$STUB_PODS" ;;
                    *) echo "${STUB_PORT_CONTAINER:-executor-1}" ;;
                esac ;;
            "info ") echo " Runtimes: io.containerd.runc.v2 nvidia runc sysbox-runc" ;;   # the "already working?" probe of install mode
            "info --format")
                case "$3" in
                    *DockerRootDir*) echo "$root" ;;
                    *Runtimes*) echo "${STUB_DOCKER_RUNTIMES:-\\"runc\\", \\"sysbox-runc\\"}" ;;
                esac ;;
            "plugin inspect")
                # the real one prints a blank line on stdout before it fails on a missing plugin
                [ -f "$st/plugin" ] || { echo; echo "Error: No such plugin: $5" >&2; exit 1; }
                case "$4" in
                    *Enabled*) echo "$enabled" ;;
                    *Env*) echo "DATA_DIR=$data_dir"; echo "LOG_LEVEL=2" ;;
                esac ;;
            "plugin install")
                [ -z "${STUB_PLUGIN_INSTALL_FAILS:-}" ] || { echo "Error response from daemon: Head https://registry-1.docker.io/v2/ashald/docker-volume-loopback/manifests/latest: net/http: TLS handshake timeout" >&2; exit 1; }
                for arg in "$@"; do case "$arg" in DATA_DIR=*) echo "true ${arg#DATA_DIR=}" > "$st/plugin" ;; esac; done ;;
            "plugin disable")
                [ -z "${STUB_PLUGIN_IN_USE:-}" ] || { echo "Error response from daemon: plugin vloopback:latest is in use" >&2; exit 1; }
                echo "false $data_dir" > "$st/plugin" ;;
            "plugin set") echo "$enabled ${4#DATA_DIR=}" > "$st/plugin" ;;
            "plugin enable") echo "true $data_dir" > "$st/plugin" ;;
            "image inspect") [ -z "${STUB_NO_VERIFY_IMAGE:-}${STUB_NO_EXECUTOR_IMAGE:-}" ] || { echo "Error: No such image: $3" >&2; exit 1; } ;;
            "volume create")
                [ -z "${STUB_VOLUME_CREATE_FAILS:-}" ] || { echo "Error response from daemon: create ${!#}: VolumeDriver.Create: no space left on device" >&2; exit 1; }
                echo "${!#}" >> "$st/volumes"
                # the daemon finished creating it after `timeout` killed the CLI
                [ -z "${STUB_VOLUME_CREATE_HANGS:-}" ] || exit 124
                echo "${!#}" ;;
            "volume inspect") if [ -n "${STUB_RELATIVE_MOUNTPOINT:-}" ]; then echo "${!#}"; else echo "/mnt/${!#}"; fi ;;
            "volume rm")
                [ -z "${STUB_VOLUME_RM_FAILS:-}" ] || { echo "Error response from daemon: remove ${!#}: VolumeDriver.Unmount: context deadline exceeded" >&2; exit 1; }
                if [ -s "$st/containers" ]; then echo "Error response from daemon: remove ${!#}: volume is in use - [$(head -1 "$st/containers")]" >&2; exit 1; fi
                echo "${!#}" >> "$st/removed" ;;
            "rm -f") grep -vx "$3" "$st/containers" > "$st/containers.new" 2>/dev/null; cat "$st/containers.new" > "$st/containers" ;;
            "run --rm")
                case " $* " in
                    *" -v "*)
                        # `timeout` killed the CLI; the container keeps running with the volume attached
                        [ -z "${STUB_VLOOPBACK_RUN_HANGS:-}" ] || { echo "$4" >> "$st/containers"; exit 124; }
                        # the probe printed its token, then docker run failed (exit) or hung (124) before completing
                        [ -z "${STUB_VLOOPBACK_RUN_EXIT:-}" ] || { echo lium-vloopback-ok; [ "$STUB_VLOOPBACK_RUN_EXIT" != 124 ] || echo "$4" >> "$st/containers"; exit "$STUB_VLOOPBACK_RUN_EXIT"; }
                        [ -z "${STUB_VLOOPBACK_MOUNT_FAILS:-}" ] && echo lium-vloopback-ok || {
                            echo "docker: Error response from daemon: failed to create task for container: OCI runtime create failed: error during container init: error setting up ID-mapped mount on path 206/fs (likely means idmapped mounts are not supported on the filesystem at this path): lstat 206: no such file or directory: unknown." >&2
                            exit 125; } ;;
                    *" --storage-opt "*)
                        [ -z "${STUB_STORAGE_OPT_UNSUPPORTED:-}" ] || { echo "docker: Error response from daemon: --storage-opt is supported only for overlay over xfs with 'pquota' mount option." >&2; exit 125; }
                        [ "${STUB_STORAGE_OPT_PROBE:-}" != hangs ] || exit 124
                        [ "${STUB_STORAGE_OPT_PROBE:-}" != errors ] || { echo "docker: Error response from daemon: failed to create task for container: context deadline exceeded" >&2; exit 125; }
                        # the root the size=1g container sees (STUB_STORAGE_ROOT_KIB: the host disk where the cap is ignored)
                        echo "Filesystem 1024-blocks Used Available Capacity Mounted on"
                        echo "overlay ${STUB_STORAGE_ROOT_KIB:-1048576} 8 1048568 1% /" ;;
                    *) [ -z "${STUB_SYSBOX_RUN_FAILS:-}" ] && echo ok || { echo "OCI runtime create failed" >&2; exit 125; } ;;
                esac ;;
        esac
        """
    ),
    "nvidia-smi": textwrap.dedent(
        """\
        #!/bin/bash
        case "$1" in
            --query-gpu=driver_version) echo "${STUB_NV_DRIVER:-580.178.04}" ;;
            --query-gpu=name) for _ in $(seq "${STUB_NV_GPUS:-8}"); do echo "${STUB_NV_NAME:-NVIDIA H100 80GB HBM3}"; done ;;
            --query-gpu=memory.total) for _ in $(seq "${STUB_NV_GPUS:-8}"); do echo "${STUB_NV_MEM_MIB:-81559}"; done ;;
            --query-gpu=name,memory.total) for _ in $(seq "${STUB_NV_GPUS:-8}"); do echo "${STUB_NV_NAME:-NVIDIA H100 80GB HBM3}, ${STUB_NV_MEM_MIB:-81559}"; done ;;
            --list-gpus) for i in $(seq "${STUB_NV_GPUS:-8}"); do echo "GPU $((i - 1)): NVIDIA H100 80GB HBM3"; done ;;
        esac
        """
    ),
    # records "<seconds> <command>" in .stub-docker/timeouts, then runs the command
    "timeout": '#!/bin/bash\necho "$*" >> "$SYSBOX_SETUP_HOST_ROOT/.stub-docker/timeouts"\nshift\nexec "$@"\n',
    "systemctl": '#!/bin/bash\necho "$*" >> "$SYSBOX_SETUP_HOST_ROOT/.stub-docker/systemctl"\n',
    # `ip -o -4 route show table all match|root NET`: STUB_DEFAULT_ROUTE covers every NET, a route of its own covers NET
    # when it matches STUB_IP_LOCAL, and one inside it exists when it matches STUB_IP_PART
    "ip": textwrap.dedent(
        """\
        #!/bin/bash
        [ -z "${STUB_IP_FAILS:-}" ] || exit 1
        case "$7" in
            match) echo "${STUB_DEFAULT_ROUTE:-default via 192.0.2.1 dev eth0}"
                   if [[ "$8" =~ ^(${STUB_IP_LOCAL:-none}) ]]; then echo "$8 dev br0 proto kernel scope link"; fi ;;
            root) if [[ "$8" =~ ^(${STUB_IP_PART:-none}) ]]; then echo "${8%.0.0/16}.16.0/20 dev eth0"; fi ;;
        esac
        """
    ),
    "apparmor_parser": '#!/bin/bash\necho "$*" >> "$SYSBOX_SETUP_HOST_ROOT/.stub-docker/apparmor"\n',
    "nvidia-container-cli": '#!/bin/bash\nprintf "cli-version: 1.17.8\\nlib-version: 1.17.8\\n"\n',
    # `apt-cache policy PKG`: the version apt would install (STUB_APT_CANDIDATE, "(none)" when the archive has none),
    # translated like real apt under STUB_APT_LANG=de unless LC_ALL=C
    "apt-cache": textwrap.dedent(
        """\
        #!/bin/bash
        label=Candidate
        [ "${STUB_APT_LANG:-}" = de ] && [ "${LC_ALL:-}" != C ] && label=Installationskandidat
        printf "%s:\\n  Installed: (none)\\n  %s: %s\\n" "$2" "$label" "${STUB_APT_CANDIDATE:-620.1.1-0ubuntu0.24.04.1}"
        """
    ),
    # the real `sysbox-runc --version`: the name alone on line 1, the version on line 2
    "sysbox-runc": '#!/bin/bash\nprintf "sysbox-runc\\n\\tversion:\\t${STUB_SYSBOX_VERSION:-0.7.2}\\n\\tcommit:\\tabc123\\n"\n',
    "fusermount3": "#!/bin/bash\nexit 0\n",
    "dpkg-query": '#!/bin/bash\nprintf "%b" "${STUB_DPKG:-}"\n',
    # loads the legacy iptables modules into the fixture /proc/modules, or fails with STUB_MODPROBE_FAILS
    "modprobe": textwrap.dedent(
        """\
        #!/bin/bash
        [ -z "${STUB_MODPROBE_FAILS:-}" ] || exit 1
        printf "ip_tables 1 0\\niptable_nat 1 0\\niptable_filter 1 0\\n" >> "$SYSBOX_SETUP_HOST_ROOT/proc/modules"
        """
    ),
    "ss": textwrap.dedent(
        """\
        #!/bin/bash
        # ss -Hltnp "sport = :PORT": one line when STUB_BUSY_PORT is that port
        port=${!#}; port=${port##*:}
        [ "${STUB_BUSY_PORT:-}" = "$port" ] && echo "LISTEN 0 128 0.0.0.0:$port 0.0.0.0:* users:((\\"${STUB_BUSY_PROC:-sshd}\\",pid=812,fd=3))"
        exit 0
        """
    ),
    "ufw": '#!/bin/bash\nprintf "%b\\n" "${STUB_UFW_STATUS:-Status: inactive}"\n',
    "df": textwrap.dedent(
        """\
        #!/bin/bash
        echo "Filesystem 1024-blocks Used Available Capacity Mounted on"
        echo "${STUB_DF_SOURCE:-/dev/nvme0n1p1} ${STUB_DF_TOTAL_KB:-1048576000} 1 ${STUB_DF_AVAIL_KB:-943718400} 1% /"
        """
    ),
}

GOOD_FILES = {
    "etc/os-release": 'NAME="Ubuntu"\nVERSION_ID="22.04"\nID=ubuntu\n',
    "proc/modules": "ip_tables 32768 3 iptable_nat,iptable_filter\niptable_nat 16384 1\niptable_filter 16384 1\n",
    "proc/driver/nvidia/version": "NVRM version: 580.178.04\n",
    "var/lib/docker/.keep": "",
}


def _bin_dir(tmp_path: Path, *, with_jq: bool, without: tuple[str, ...] = ()) -> Path:
    """Stubs first, then the real tools the checks need — never the host's jq unless asked."""
    stubs = tmp_path / "bin"
    stubs.mkdir(exist_ok=True)
    for name, body in STUBS.items():
        if name in without:
            (stubs / name).unlink(missing_ok=True)
            continue
        path = stubs / name
        path.write_text(body)
        path.chmod(0o755)
    tools = REAL_TOOLS + (["jq"] if with_jq else [])
    for tool in tools:
        real = shutil.which(tool)
        if real is None:
            if tool == "jq":
                pytest.skip("jq not installed")
            raise RuntimeError(f"{tool} not on PATH")
        link = stubs / tool
        if not link.exists():
            link.symlink_to(real)
    return stubs


def _host_root(tmp_path: Path, files: dict[str, str | None] | None = None) -> Path:
    """The fixture tree the script reads through SYSBOX_SETUP_HOST_ROOT; a None value leaves that file out."""
    root = tmp_path / "root"
    (root / ".stub-docker").mkdir(parents=True, exist_ok=True)
    for rel, content in {**GOOD_FILES, **(files or {})}.items():
        if content is None:
            continue
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return root


def _script_copy(tmp_path: Path) -> Path:
    """The script in its own directory, so the `.env` it may read next to itself is the test's, never the checkout's."""
    copy_dir = tmp_path / "executor"
    copy_dir.mkdir(exist_ok=True)
    copy = copy_dir / "nvidia_docker_sysbox_setup.sh"
    shutil.copy(SCRIPT, copy)
    return copy


class CheckResult(NamedTuple):
    rc: int
    output: str
    fix_count: int


def run_check(
    tmp_path: Path,
    function: str,
    *,
    env: dict[str, str] | None = None,
    files: dict[str, str | None] | None = None,
    with_jq: bool = False,
    without: tuple[str, ...] = (),
) -> CheckResult:
    """Source the installer's functions and run one check."""
    stubs = _bin_dir(tmp_path, with_jq=with_jq, without=without)
    root = _host_root(tmp_path, files)
    bash_snippet = (
        f"SYSBOX_SETUP_LIB=1 . {SCRIPT}\nset +e\n{function}\nrc=$?\necho \"RC=$rc FIX=$PREFLIGHT_FIX PASS=$PREFLIGHT_PASS SKIP=$PREFLIGHT_SKIP\"\n"
    )
    proc = subprocess.run(
        ["bash", "-c", bash_snippet],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={"PATH": str(stubs), "SYSBOX_SETUP_HOST_ROOT": str(root), **(env or {})},
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = ANSI.sub("", proc.stdout)
    summary_counters = dict(kv.split("=") for kv in out.strip().splitlines()[-1].split())
    return CheckResult(int(summary_counters["RC"]), out, int(summary_counters["FIX"]))


def run_script(
    tmp_path: Path,
    *args: str,
    env: dict[str, str] | None = None,
    files: dict[str, str | None] | None = None,
    without: tuple[str, ...] = (),
) -> subprocess.CompletedProcess[str]:
    """The installer itself, as a provider runs it, with the same stubs and fixture tree; stdout without colour."""
    stubs = _bin_dir(tmp_path, with_jq=False, without=without)
    root = _host_root(tmp_path, files)
    proc = subprocess.run(
        ["bash", str(_script_copy(tmp_path)), *args],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        cwd=tmp_path,
        env={"PATH": str(stubs), "SYSBOX_SETUP_HOST_ROOT": str(root), **(env or {})},
    )
    proc.stdout = ANSI.sub("", proc.stdout)
    return proc


pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="bash installer")


# ── kernel ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("kernel", "installed", "packages"),
    [
        ("5.15.0-130-generic", "", "linux-generic-hwe-22.04"),
        ("5.15.0-1121-nvidia", "", "linux-nvidia-hwe-22.04"),
        # the prebuilt driver modules of the running kernel line, not the per-build package next to them
        (
            "5.15.0-1121-nvidia",
            "ii linux-modules-nvidia-570-server-open-5.15.0-1121-nvidia\\nii linux-modules-nvidia-570-server-open-nvidia\\n",
            "linux-nvidia-hwe-22.04 linux-modules-nvidia-570-server-open-nvidia-hwe-22.04",
        ),
    ],
)
def test_an_old_2204_kernel_gets_the_newer_kernel_of_its_own_line(tmp_path, kernel, installed, packages):
    rc, out, _ = run_check(tmp_path, "check_kernel", env={"STUB_KERNEL": kernel, "STUB_DPKG": installed})
    assert rc == 1
    assert f"sudo apt-get install -y {packages} && sudo reboot" in out


def test_an_old_kernel_and_an_old_driver_are_named_in_one_run(tmp_path):
    proc = run_script(tmp_path, env={"STUB_KERNEL": "5.15.0-130-generic", "STUB_NV_DRIVER": "570.1.1"})
    assert proc.returncode == 1
    assert "is below 5.19" in proc.stdout and "NVIDIA driver 570.1.1 is below" in proc.stdout
    # run in the printed order, the two lines reboot the host once, after both installs
    assert "sudo apt-get install -y linux-generic-hwe-22.04   # no reboot yet" in proc.stdout
    assert proc.stdout.count("sudo reboot") == 1


# ── docker ───────────────────────────────────────────────────────────────────


def test_docker_29_0_passes_but_says_untested(tmp_path):
    rc, out, _ = run_check(tmp_path, "check_docker", env={"STUB_DOCKER_VERSION": "29.0.1"})
    assert rc == 0
    assert "PASS Docker 29.0.1 (29.0 is untested with sysbox" in out


def test_docker_29_1_passes_plainly(tmp_path):
    rc, out, _ = run_check(tmp_path, "check_docker", env={"STUB_DOCKER_VERSION": "29.1.3"})
    assert rc == 0
    assert "PASS Docker 29.1.3.\n" in out


# ── nvidia ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("driver", "required"),
    [
        ("580.65.06", "580.178.04"),   # the old minimum is below its branch's floor
        ("570.1.1", "580.178.04"),     # below every branch: the lowest floor
        ("595.84", "595.91.07"),
        ("590.48.01", "595.91.07"),    # an unlisted branch takes the next listed one up
    ],
)
def test_a_driver_below_its_branch_floor_is_a_fix_naming_that_floor(tmp_path, driver, required):
    rc, out, _ = run_check(tmp_path, "check_nvidia_driver", env={"STUB_NV_DRIVER": driver})
    assert rc == 1
    assert f"NVIDIA driver {driver} is below {required}, the validators' minimum for its branch" in out
    assert "After the reboot: " in out and " --check" in out


@pytest.mark.parametrize(
    ("driver", "candidate", "branch_driver"),
    [
        ("590.48.01", "595.84-0ubuntu0.24.04.1", "595-branch driver 595.91.07"),   # apt's release is below the floor
        ("570.1.1", "(none)", "580-branch driver 580.178.04"),                    # the archive has no such package
    ],
)
def test_no_apt_command_when_apt_would_install_a_driver_below_the_floor(tmp_path, driver, candidate, branch_driver):
    rc, out, _ = run_check(tmp_path, "check_nvidia_driver", env={"STUB_NV_DRIVER": driver, "STUB_APT_CANDIDATE": candidate})
    assert rc == 1
    assert "apt-get install" not in out
    assert f"Install NVIDIA's {branch_driver} or later from your vendor" in out


def test_apt_output_in_another_language_still_finds_the_package(tmp_path):
    rc, out, _ = run_check(tmp_path, "check_nvidia_driver", env={"STUB_NV_DRIVER": "590.48.01", "STUB_APT_LANG": "de"})
    assert rc == 1
    assert "sudo apt-get install -y nvidia-driver-595-server && sudo reboot   # stop rentals first; apt installs 620.1.1" in out


@pytest.mark.parametrize(
    ("env", "without"),
    [
        ({"STUB_NV_DRIVER": "590.48.01", "STUB_APT_CANDIDATE": "(none)"}, ()),   # a held driver
        ({"STUB_APT_CANDIDATE": "(none)"}, ("nvidia-smi",)),                      # no driver
        ({"STUB_NV_DRIVER": "590.48.01"}, ("apt-cache",)),                        # no apt at all
    ],
)
def test_the_whole_script_prints_the_driver_fix_lines_with_no_apt_candidate(tmp_path, env, without):
    # the script runs under set -e, which run_check turns off: only a whole-script run shows a fix line cut short
    proc = run_script(tmp_path, "--check", env=env, without=without)
    assert "or later from your vendor" in proc.stdout
    assert "After the reboot: " in proc.stdout


def test_the_branch_list_and_minimum_match_the_validators_defaults():
    """the preflight carries a copy of the validators' defaults; this keeps the copy from drifting"""
    config = (Path(SCRIPT).parents[1] / "validators" / "src" / "core" / "config.py").read_text()
    script = Path(SCRIPT).read_text()
    floors = re.search(r'NVIDIA_DRIVER_BRANCH_FLOORS: str = Field\([^)]*default="([^"]+)"', config).group(1)
    minimum = re.search(r'MIN_NVIDIA_DRIVER_VERSION: str = Field\([^)]*default="([^"]+)"', config).group(1)
    assert re.search(r'^NVIDIA_DRIVER_BRANCH_FLOORS="([^"]+)"', script, re.M).group(1).split() == floors.split(",")
    assert re.search(r'^MIN_NVIDIA_DRIVER="([^"]+)"', script, re.M).group(1) == minimum


@pytest.mark.parametrize("driver", ["580.178.04", "595.91.07", "610.57.04", "620.1.1"])
def test_a_driver_at_its_branch_floor_or_above_every_branch_passes(tmp_path, driver):
    rc, out, _ = run_check(tmp_path, "check_nvidia_driver", env={"STUB_NV_DRIVER": driver})
    assert rc == 0
    assert f"PASS NVIDIA driver {driver} (8 GPU(s))." in out


# ── iptables modules (ticket-0309) ───────────────────────────────────────────


def _gpu(pci_id: str) -> dict[str, str]:
    return {"sys/bus/pci/devices/0000:17:00.0/uevent": f"DRIVER=nvidia\nPCI_CLASS=30200\nPCI_ID=10DE:{pci_id}\n"}


@pytest.mark.parametrize(
    ("env", "files", "package"),
    [
        ({"STUB_NV_DRIVER": "570.1.1"}, {}, "nvidia-driver-580-server &&"),
        ({"STUB_NV_DRIVER": "570.1.1"}, {"proc/driver/nvidia/version": "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  570.1.1\n"}, "nvidia-driver-580-server-open"),
        ({"STUB_NV_DRIVER": "570.1.1"}, _gpu("2B85"), "nvidia-driver-580-server-open"),   # RTX 5090
        # the package is the required version's branch, never a branch below it
        ({"STUB_NV_DRIVER": "595.84"}, {}, "nvidia-driver-595-server &&"),
        ({"STUB_NV_DRIVER": "590.48.01"}, _gpu("2B85"), "nvidia-driver-595-server-open &&"),   # RTX 5090
    ],
)
def test_driver_fix_keeps_the_open_module_where_it_is_needed(tmp_path, env, files, package):
    rc, out, _ = run_check(tmp_path, "check_nvidia_driver", env=env, files=files)
    assert rc == 1
    assert f"sudo apt-get install -y {package}" in out


def test_the_driver_fix_moves_fabric_manager_along_where_it_is_installed(tmp_path):
    _bin_dir(tmp_path, with_jq=False)
    fabric = tmp_path / "bin" / "nv-fabricmanager"
    fabric.write_text("#!/bin/bash\n")
    fabric.chmod(0o755)
    _, out, _ = run_check(tmp_path, "check_nvidia_driver", env={"STUB_NV_DRIVER": "570.1.1"})
    assert "sudo apt-get install -y nvidia-driver-580-server nvidia-fabricmanager-580 && sudo reboot" in out


_KERNELS = "ii  linux-image-6.8.0-90-generic\\nii  linux-image-generic-hwe-24.04\\nrc  linux-image-aws\\n"


@pytest.mark.parametrize("installed", [False, True])
@pytest.mark.parametrize(
    ("kernels", "fix"),
    [
        (_KERNELS, "sudo apt-get install -y linux-modules-nvidia-580-server-generic-hwe-24.04 linux-modules-nvidia-580-server-6.8.0-90-generic nvidia-driver-580-server nvidia-dkms-580-server- && sudo reboot"),
        ("", "turn it off in the BIOS/UEFI setup"),   # a kernel Ubuntu signs no driver for
    ],
)
def test_with_secure_boot_the_fix_is_ubuntus_signed_driver(tmp_path, installed, kernels, fix):
    # 29 Dec 2026: the module DKMS builds is refused ("Key was rejected by service"), and the fix said to reboot again
    mokutil = _bin_dir(tmp_path, with_jq=False) / "mokutil"
    mokutil.write_text("#!/bin/bash\necho SecureBoot enabled\n")
    mokutil.chmod(0o755)
    env = {"STUB_DPKG": kernels, "STUB_NV_DRIVER": "NVIDIA-SMI has failed because it couldn't communicate"}
    rc, out, _ = run_check(tmp_path, "check_nvidia_driver", env=env, without=() if installed else ("nvidia-smi",))
    assert rc == 1 and fix in out
    assert ("Secure Boot is on and refuses a driver built on this machine" in out) == installed


@pytest.mark.parametrize("missing", ["nvidia", "6.8.0-90-generic", "6.8.0-45-generic"])
def test_secure_boot_fix_keeps_dkms_when_an_installed_kernel_has_no_signed_modules(tmp_path, monkeypatch, missing):
    monkeypatch.setitem(STUBS, "mokutil", "#!/bin/bash\necho SecureBoot enabled\n")
    monkeypatch.setitem(STUBS, "apt-cache", f'#!/bin/bash\n[[ "$2" != *-{missing} ]] && echo "Candidate: 580.178.04"\n')
    env = {"STUB_NV_DRIVER": "580.65.06", "STUB_DPKG": f"ii  linux-image-generic\\nii  linux-image-{missing}\\nii  linux-image-6.8.0-90-generic\\n"}
    rc, out, _ = run_check(tmp_path, "check_nvidia_driver", env=env)
    assert rc == 1 and "turn it off in the BIOS/UEFI setup" in out
    assert "nvidia-dkms-580-server-" not in out


@pytest.mark.parametrize(
    ("pci_id", "package"),
    [
        ("2901", "nvidia-driver-580-server-open"),   # B200, the lowest Blackwell id
        ("3182", "nvidia-driver-580-server-open"),   # B300
        ("28B0", "nvidia-driver-580-server &&"),   # RTX 2000 Ada
        ("1DB6", "nvidia-driver-580-server &&"),   # V100: the open module does not run on it
    ],
)
def test_without_a_driver_the_pci_id_picks_the_module(tmp_path, pci_id, package):
    rc, out, _ = run_check(tmp_path, "check_nvidia_driver", files=_gpu(pci_id), without=("nvidia-smi",))
    assert rc == 1
    assert f"sudo apt-get install -y {package}" in out


@pytest.mark.parametrize(
    "other",
    [
        "PCI_CLASS=40300\nPCI_ID=10DE:2F80\n",   # audio function of an older card
        "DRIVER=vfio-pci\nPCI_CLASS=30200\nPCI_ID=10DE:2901\n",   # B200 handed to a virtual machine
    ],
)
def test_a_device_this_host_does_not_drive_does_not_pick_the_open_module(tmp_path, other):
    # one is read before the V100 and one after it
    files = _gpu("1DB6") | {f"sys/bus/pci/devices/0000:{slot}:00.0/uevent": other for slot in ("16", "18")}
    _, out, _ = run_check(tmp_path, "check_nvidia_driver", files=files, without=("nvidia-smi",))
    assert "sudo apt-get install -y nvidia-driver-580-server &&" in out


# ── disk >= 1.5x VRAM (validators' MIN_DISK_TO_VRAM_RATE) ────────────────────


def test_disk_rule_uses_nvidia_smi_memory(tmp_path):
    # 8 x 81559 MiB = 637.2 GB VRAM needs 955.8 GB; the stub disk is 1000.0 GB
    rc, out, _ = run_check(tmp_path, "check_total_disk_for_vram")
    assert rc == 0, out
    assert "(1.5x of 637.2 GB VRAM)" in out


def test_gb10_unified_memory_counts_host_ram_like_the_validator(tmp_path):
    # DGX Spark: nvidia-smi prints [N/A] for memory.total; the validator's scrape takes the host RAM
    env = {"STUB_NV_GPUS": "1", "STUB_NV_NAME": "NVIDIA GB10", "STUB_NV_MEM_MIB": "[N/A]", "STUB_DF_TOTAL_KB": str(100 * 1024 * 1024)}
    files = {"proc/meminfo": "MemTotal:       127535272 kB\nMemFree:        1000 kB\n"}
    rc, out, _ = run_check(tmp_path, "check_total_disk_for_vram", env=env, files=files)
    assert rc == 1, out
    assert "(1.5x of 121.6 GB VRAM)" in out and "SKIP Disk" not in out


def test_unknown_card_without_memory_is_still_skipped(tmp_path):
    env = {"STUB_NV_GPUS": "1", "STUB_NV_NAME": "NVIDIA Other", "STUB_NV_MEM_MIB": "[N/A]"}
    rc, out, _ = run_check(tmp_path, "check_total_disk_for_vram", env=env, files={"proc/meminfo": "MemTotal: 1000 kB\n"})
    assert rc == 0
    assert "nvidia-smi reports no GPU memory" in out


# ── free disk for the node's images and VerifyX's storage test ───────────────


def test_free_disk_needs_room_for_the_images_before_the_first_pull(tmp_path):
    # a 100 GB disk passes the 1.5x VRAM rule for one 48 GB card and then fails VerifyX
    env = {"STUB_DF_AVAIL_KB": str(97 * 1024 * 1024), "STUB_NO_EXECUTOR_IMAGE": "1"}
    rc, out, _ = run_check(tmp_path, "check_free_disk_for_node", env=env)
    assert rc == 1
    assert "FIX  Free disk 97.0 GB on " in out and "is below 130 GB" in out
    assert "Use a disk of at least 140 GB" in out


@pytest.mark.parametrize(
    ("source", "unused_gb", "offered"),
    [
        ("/dev/mapper/ubuntu--vg-ubuntu--lv", "400.00", True),
        ("/dev/mapper/ubuntu--vg-ubuntu--lv", "20.00", False),  # still too small after it
        ("/dev/mapper/ubuntu--vg-ubuntu--lv", "", False),  # vgs could not read the group
        ("/dev/sdb1", "400.00", False),  # Docker's directory is on another disk
    ],
)
def test_a_disk_ubuntus_installer_left_unused_is_named_as_the_fix(tmp_path, monkeypatch, source, unused_gb, offered):
    # the installer's default is a 100 GiB system volume on any disk over 200 GiB
    monkeypatch.setitem(STUBS, "vgs", f'#!/bin/bash\necho "  {unused_gb}"\n')
    env = {"STUB_DF_SOURCE": source, "STUB_DF_AVAIL_KB": str(93 * 1024 * 1024), "STUB_NO_EXECUTOR_IMAGE": "1"}
    rc, out, _ = run_check(tmp_path, "check_free_disk_for_node", env=env)
    assert rc == 1 and "FIX  Free disk 93.0 GB on " in out
    assert ("left 400 GB of this disk unused" in out) == offered
    assert ("sudo lvextend -r -l +100%FREE /dev/ubuntu-vg/ubuntu-lv" in out) == offered


def _host_with_docker_on_its_own_disk(tmp_path, *, root_fs="ext2/ext3", root_device="2", images="", classic_container=False, failing="", config="{}", flags=""):
    """data-root on a 200 GB disk, Docker 29's image store on the system disk with 46 GB free."""
    bin_dir = _bin_dir(tmp_path, with_jq=False)
    for name, body in {
        "docker": f"""[ "$*" != "{failing}" ] || exit 1
            case "$*" in
            *DriverStatus*) echo '[["driver-type","io.containerd.snapshotter.v1"]]' ;;
            *DockerRootDir*) echo "$SYSBOX_SETUP_HOST_ROOT/var/lib/docker" ;;
            "images -q") echo -n "{images}" ;;
            "image inspect"*) exit 1 ;;
            esac""",
        "systemctl": f'echo "{{ path=/usr/bin/dockerd ; argv[]=/usr/bin/dockerd -H fd:// {flags} ; }}"',
        "stat": f'case "$*" in "-f "*) echo {root_fs} ;; *containerd) echo 1 ;; *) echo {root_device} ;; esac',
        "df": 'echo header; case "$*" in *containerd) free=46 ;; *) free=190 ;; esac; echo "/dev/x 1 1 $((free * 1048576)) 1% /"',
    }.items():
        (bin_dir / name).unlink(missing_ok=True)  # may be a link to the real tool
        (bin_dir / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_dir / name).chmod(0o755)
    files = {"var/lib/containerd/.keep": "", "var/lib/docker/.keep": "", "etc/docker/daemon.json": config}
    if classic_container:
        files["var/lib/docker/containers/abc123/config.v2.json"] = "{}"
    return files


@pytest.mark.parametrize(
    ("host", "moves"),
    [
        ({}, True),
        ({"images": "abc123"}, False),       # switching would hide what Docker already has
        ({"classic_container": True}, False),
        ({"failing": "ps -aq"}, False),      # a listing killed before it prints looks like an empty Docker
        ({"failing": "images -q"}, False),
        ({"root_fs": "btrfs"}, True),
        ({"root_fs": "zfs"}, False),         # Ubuntu 22.04's ZFS can't carry overlay2
        ({"root_device": "1"}, False),       # one disk: nothing to win
        ({"config": '{"storage-driver": "overlayfs"}'}, False),   # Docker would not start without its store
        ({"flags": "--storage-driver=overlayfs"}, False),
    ],
)
def test_the_images_go_to_the_owners_docker_disk_only_while_docker_is_empty(tmp_path, monkeypatch, host, moves):
    # 29 Dec 2026: a 200 GB disk at /var/lib/docker stayed empty and VerifyX found 48 GB on the system disk
    files = _host_with_docker_on_its_own_disk(tmp_path, **host)
    monkeypatch.setattr(sys.modules[__name__], "_bin_dir", lambda *a, **k: tmp_path / "bin")
    rc, _, _ = run_check(tmp_path, "data_root_should_hold_the_images", files=files)
    assert (rc == 0) == moves
    rc, out, _ = run_check(tmp_path, "check_free_disk_for_node", files=files)
    assert rc == 1 and "FIX  Free disk 46.0 GB on " in out and "/var/lib/containerd is below 130 GB" in out
    # the node may be rented: drain first and follow the guide, no inline switch or restart
    assert "wait until every rental on the node has ended" in out and 'name=lium-storage-\' and \'sudo pgrep -f "(backup|restore)_storage[.]py"\' print nothing' in out and "docs.lium.io/providers/nodes/docker-storage" in out
    assert "containerd-snapshotter" not in out and "systemctl restart docker" not in out


def test_free_disk_needs_only_the_storage_test_once_the_images_are_pulled(tmp_path):
    rc, out, _ = run_check(tmp_path, "check_free_disk_for_node", env={"STUB_DF_AVAIL_KB": str(120 * 1024 * 1024)})
    assert rc == 0, out
    assert "PASS Free disk 120.0 GB on " in out and ">= 100 GB" in out


def test_free_disk_just_below_100_gib_is_not_rounded_up(tmp_path):
    env = {"STUB_DF_AVAIL_KB": str(100 * 1024 * 1024 - 40000)}
    rc, out, _ = run_check(tmp_path, "check_free_disk_for_node", env=env)
    assert rc == 1, out
    assert "FIX  Free disk 100.0 GB on " in out


# ── data-root on a loop image (DAH-5150) ─────────────────────────────────────


def test_data_root_on_a_buffered_loop_gets_the_direct_io_fix(tmp_path):
    env = {"STUB_DF_SOURCE": "/dev/loop7"}
    rc, out, _ = run_check(tmp_path, "check_data_root_loop_dio", env=env, files={"sys/block/loop7/loop/dio": "0\n"})
    assert rc == 1
    assert "is on the loop device /dev/loop7 without direct I/O" in out
    assert "With no rental running: sudo losetup --direct-io=on /dev/loop7" in out


def test_data_root_on_a_direct_io_loop_passes(tmp_path):
    env = {"STUB_DF_SOURCE": "/dev/loop7"}
    rc, out, _ = run_check(tmp_path, "check_data_root_loop_dio", env=env, files={"sys/block/loop7/loop/dio": "1\n"})
    assert rc == 0
    assert "on /dev/loop7 with direct I/O." in out


def test_data_root_on_a_real_disk_is_not_reported(tmp_path):
    rc, out, fixes = run_check(tmp_path, "check_data_root_loop_dio")
    assert (rc, fixes) == (0, 0)
    assert "loop" not in out


# ── ports ────────────────────────────────────────────────────────────────────


# ── sysbox probe ─────────────────────────────────────────────────────────────


# ── vloopback: size-limited volumes (ticket-0331) ────────────────────────────
# ticket-0331, 22 Sep 2026: the fix support sent the provider by hand was "give the plugin an absolute data
# directory, then run `docker volume create -d vloopback -o size=10G t && docker volume inspect t`; the
# Mountpoint must start with /". Install mode now does that itself; these pin the three host shapes.

MUTATIONS = ("plugin install", "plugin disable", "plugin set", "plugin enable")


def _stub_state(tmp_path: Path) -> Path:
    return tmp_path / "root" / ".stub-docker"


def _docker_calls(tmp_path: Path) -> list[str]:
    calls = _stub_state(tmp_path) / "calls"
    return calls.read_text().splitlines() if calls.exists() else []


def _plugin_changes(tmp_path: Path) -> list[str]:
    return [call for call in _docker_calls(tmp_path) if call.startswith(MUTATIONS)]


@pytest.mark.parametrize("seed", ["absent", "relative"])
def test_check_asks_for_the_disk_limit_where_rentals_get_none(tmp_path, seed):
    rc, out, fix = run_check(
        tmp_path, "check_vloopback", env={"STUB_VLOOPBACK": seed, "STUB_STORAGE_OPT_UNSUPPORTED": "1"}
    )
    assert rc == 1 and fix == 1
    assert "FIX  Docker here cannot limit a container's disk" in out
    assert 'sudo "$HOME/.local/bin/lium" gpu-splitting setup --device' in out
    assert not [call for call in _docker_calls(tmp_path) if call.startswith(("volume ", "plugin "))]


def test_check_asks_for_the_disk_limit_where_docker_accepts_the_size_and_ignores_it(tmp_path):
    # DAH-7639: the containerd snapshotter takes --storage-opt size=1g, and the container sees the whole host disk
    rc, out, fix = run_check(tmp_path, "check_vloopback", env={"STUB_STORAGE_ROOT_KIB": "258932720"})
    assert rc == 1 and fix == 1
    assert "FIX  Docker here cannot limit a container's disk" in out
    assert any("--storage-opt size=1g" in call and call.endswith("df -kP /") for call in _docker_calls(tmp_path))


def test_check_passes_the_disk_limit_when_the_container_sees_a_1g_root(tmp_path):
    rc, out, _ = run_check(tmp_path, "check_vloopback")
    assert "cannot limit a container's disk" not in out
    assert rc == 0


def test_install_mode_does_not_change_the_plugin_under_a_rental(tmp_path):
    proc = run_script(tmp_path, env={"STUB_VLOOPBACK": "relative", "STUB_PODS": "pod_4f1c"})
    assert proc.returncode == 1
    assert "do not work on this host: rentals found (pod_4f1c)" in proc.stdout
    assert _plugin_changes(tmp_path) == []

# ── fuse3 ───────────────────────────────────────────────────────────────────

APPARMOR_RULE = "mount fstype=@{fuse_types} -> /var/lib/sysboxfs/**,"
APPARMOR_UMOUNT_RULE = "umount /var/lib/sysboxfs/**,"
BOTH_RULES = APPARMOR_RULE + "\n" + APPARMOR_UMOUNT_RULE + "\n"
APPARMOR_ON = {
    "sys/module/apparmor/parameters/enabled": "Y\n",
    "sys/kernel/security/apparmor/profiles": "fusermount3 (enforce)\n",
    "etc/apparmor.d/fusermount3": "profile fusermount3 {}\n",
}
# apparmor=0: the kernel holds no profiles, the file stays on disk
APPARMOR_OFF = {"sys/module/apparmor/parameters/enabled": "N\n", "etc/apparmor.d/fusermount3": "profile fusermount3 {}\n"}


def test_ubuntu_2604_fusermount3_profile_without_the_sysboxfs_rule_is_a_fix(tmp_path):
    rc, out, fixes = run_check(
        tmp_path, "check_fusermount3_apparmor", files=APPARMOR_ON
    )
    assert (rc, fixes) == (1, 1)
    assert "FIX  The AppArmor profile /etc/apparmor.d/fusermount3 (Ubuntu 26.04)" in out
    assert f"printf '%s\\n' '{APPARMOR_RULE}'" in out


def test_install_reloads_the_profile_even_when_an_earlier_run_already_wrote_the_rule(tmp_path):
    # an earlier run may have appended the rule and then failed to reload: a rerun must retry the reload
    files = {**APPARMOR_ON, "etc/apparmor.d/local/fusermount3": BOTH_RULES}
    rc, _, _ = run_check(tmp_path, "allow_sysboxfs_in_fusermount3_apparmor", files=files)
    assert rc == 0
    assert (tmp_path / "root/.stub-docker/apparmor").read_text() == "-r /etc/apparmor.d/fusermount3\n"
    assert (tmp_path / "root/etc/apparmor.d/local/fusermount3").read_text() == BOTH_RULES


def test_a_profile_with_only_the_mount_rule_is_a_fix_and_the_install_adds_the_umount_rule(tmp_path):
    # without umount a stopped container's sysbox-fs mount stays behind and every next job start fails
    files = {**APPARMOR_ON, "etc/apparmor.d/local/fusermount3": APPARMOR_RULE + "\n"}
    rc, out, fixes = run_check(tmp_path, "check_fusermount3_apparmor", files=files)
    assert (rc, fixes) == (1, 1)

    rc, _, _ = run_check(tmp_path, "allow_sysboxfs_in_fusermount3_apparmor", files=files)
    local = (tmp_path / "root/etc/apparmor.d/local/fusermount3").read_text()
    assert rc == 0
    assert (local.count(APPARMOR_RULE), local.count(APPARMOR_UMOUNT_RULE)) == (1, 1)


def test_install_mode_adds_the_umount_rule_on_a_host_where_sysbox_already_works(tmp_path):
    # a hand-added mount-only rule means sysbox already starts containers, so the run takes the "already working" exit
    files = {**APPARMOR_ON, "etc/apparmor.d/local/fusermount3": APPARMOR_RULE + "\n"}
    proc = run_script(tmp_path, files=files)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Sysbox is already working." in proc.stdout
    local = (tmp_path / "root/etc/apparmor.d/local/fusermount3").read_text()
    assert (local.count(APPARMOR_RULE), local.count(APPARMOR_UMOUNT_RULE)) == (1, 1)
    assert (tmp_path / "root/.stub-docker/apparmor").read_text() == "-r /etc/apparmor.d/fusermount3\n"


def test_install_mode_adds_the_umount_rule_before_a_rental_stops_the_run(tmp_path):
    # no local VERIFY_IMAGE and a pod_* rental: the run exits at abort_on_active_rentals, after the repair
    files = {**APPARMOR_ON, "etc/apparmor.d/local/fusermount3": APPARMOR_RULE + "\n"}
    proc = run_script(tmp_path, env={"STUB_PODS": "pod_4f1c", "STUB_NO_VERIFY_IMAGE": "1"}, files=files)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "Rentals found (pod_* containers, running or stopped). Cannot proceed." in proc.stdout
    local = (tmp_path / "root/etc/apparmor.d/local/fusermount3").read_text()
    assert (local.count(APPARMOR_RULE), local.count(APPARMOR_UMOUNT_RULE)) == (1, 1)
    assert (tmp_path / "root/.stub-docker/apparmor").read_text() == "-r /etc/apparmor.d/fusermount3\n"


@pytest.mark.parametrize(
    "local",
    [APPARMOR_RULE + "\n# " + APPARMOR_UMOUNT_RULE + "\n", "# " + APPARMOR_UMOUNT_RULE + "\n"],
    ids=["mount-and-commented-umount", "only-commented-umount"],
)
def test_a_commented_rule_does_not_count_and_the_install_adds_it(tmp_path, local):
    # AppArmor ignores a commented line, so the rule it carries is still missing
    files = {**APPARMOR_ON, "etc/apparmor.d/local/fusermount3": local}
    rc, _, fixes = run_check(tmp_path, "check_fusermount3_apparmor", files=files)
    assert (rc, fixes) == (1, 1)

    rc, _, _ = run_check(tmp_path, "allow_sysboxfs_in_fusermount3_apparmor", files=files)
    active = [line.strip() for line in (tmp_path / "root/etc/apparmor.d/local/fusermount3").read_text().splitlines()]
    assert rc == 0
    assert (active.count(APPARMOR_RULE), active.count(APPARMOR_UMOUNT_RULE)) == (1, 1)


def test_install_gives_sysbox_services_time_to_start_and_a_restart(tmp_path):
    # sysbox-ce 0.7.1: 10 s (fs) / 45 s (mgr) start timeouts and no Restart=, so a slow boot left sysbox down
    rc, _, _ = run_check(tmp_path, "install_sysbox_restart_dropins")
    assert rc == 0
    for svc in ("sysbox-fs", "sysbox-mgr"):
        dropin = tmp_path / f"root/etc/systemd/system/{svc}.service.d/lium-restart.conf"
        assert dropin.read_text() == "[Service]\nTimeoutStartSec=90\nRestart=on-failure\nRestartSec=5\n"
    assert (tmp_path / "root/.stub-docker/systemctl").read_text() == "daemon-reload\n"


SYSBOX_DROPINS = {
    f"etc/systemd/system/{svc}.service.d/lium-restart.conf": "[Service]\nRestart=on-failure\n"
    for svc in ("sysbox-fs", "sysbox-mgr")
}


def test_check_sysbox_tells_a_node_without_the_restart_dropins_to_rerun_the_installer(tmp_path):
    rc, out, fixes = run_check(tmp_path, "check_sysbox")
    assert (rc, fixes) == (1, 1)
    assert "restart-on-failure drop-in" in out


def test_check_sysbox_passes_with_the_restart_dropins(tmp_path):
    rc, _, fixes = run_check(tmp_path, "check_sysbox", files=SYSBOX_DROPINS)
    assert (rc, fixes) == (0, 0)


def test_install_with_apparmor_off_skips_the_reload(tmp_path):
    # apparmor_parser fails with AppArmor off (apparmor=0); the install must not stop on it
    files = APPARMOR_OFF
    rc, _, _ = run_check(tmp_path, "allow_sysboxfs_in_fusermount3_apparmor", files=files)
    assert rc == 0
    assert not (tmp_path / "root/.stub-docker/apparmor").exists()


def test_install_leaves_a_profile_the_provider_disabled_unloaded(tmp_path):
    # aa-disable unloads the profile and links it under disable/; the file stays, AppArmor stays on. A reload would load
    # it back and confine every fusermount3 again, e.g. FUSE mounts under /srv
    files = {
        **APPARMOR_ON,
        "sys/kernel/security/apparmor/profiles": "man_groff (enforce)\n",
        "etc/apparmor.d/disable/fusermount3": "",
        "etc/apparmor.d/local/fusermount3": APPARMOR_RULE + "\n",
    }
    proc = run_script(tmp_path, env={"STUB_PODS": "pod_4f1c", "STUB_NO_VERIFY_IMAGE": "1"}, files=files)
    assert "Rentals found (pod_* containers, running or stopped). Cannot proceed." in proc.stdout
    assert not (tmp_path / "root/.stub-docker/apparmor").exists()
    assert (tmp_path / "root/etc/apparmor.d/local/fusermount3").read_text() == APPARMOR_RULE + "\n"
    rc, out, fixes = run_check(tmp_path, "check_fusermount3_apparmor", files=files)
    assert (rc, fixes) == (0, 0)
    assert "PASS fusermount3 may mount and unmount sysbox-fs" in out


@pytest.mark.parametrize(
    "files",
    [
        {},
        {**APPARMOR_ON, "etc/apparmor.d/local/fusermount3": BOTH_RULES},
        APPARMOR_OFF,
    ],
    ids=["no-profile", "rule-in-local", "apparmor-off"],
)
def test_fusermount3_without_a_profile_or_with_the_rule_passes(tmp_path, files):
    rc, out, _ = run_check(tmp_path, "check_fusermount3_apparmor", files=files)
    assert rc == 0
    assert "PASS fusermount3 may mount and unmount sysbox-fs" in out


# ── the script as a provider runs it ─────────────────────────────────────────


def test_install_mode_stops_on_a_stopped_rental(tmp_path):
    # a renter's stopped pod is still a rental
    proc = run_script(tmp_path, env={"STUB_SYSBOX_VERSION": "0.6.6", "STUB_STOPPED_POD": "pod_abc123"})
    assert proc.returncode == 1
    assert "Rentals found (pod_* containers, running or stopped). Cannot proceed." in proc.stdout
    assert "docker ps -a --filter name=pod_" in proc.stdout
    assert "pod_abc123" in proc.stdout
    assert "Removing stopped containers" not in proc.stdout


def test_install_mode_waits_for_a_running_backup(tmp_path):
    # it used to be an "unknown container", which the script told the provider to stop by hand
    proc = run_script(tmp_path, env={"STUB_SYSBOX_VERSION": "0.6.6", "STUB_RUNNING": "lium-storage-0a1b2c3d-4e5"})
    assert proc.returncode == 1
    assert "A renter's backup or restore is running" in proc.stdout, proc.stdout + proc.stderr
    assert "Unknown containers found" not in proc.stdout
    assert not [c for c in _docker_calls(tmp_path) if c.startswith("stop")]


def test_install_mode_keeps_the_default_job(tmp_path):
    # the Default Job (filler_*) is not an unknown container; the install stops it, keeps it and starts it again
    proc = run_script(
        tmp_path,
        env={"STUB_SYSBOX_VERSION": "0.6.6", "STUB_RUNNING": "filler_abc", "STUB_ALL_CONTAINERS": "aaa filler_abc\nbbb old_one"},
    )
    # the stub host cannot fetch packages, so the run ends at step 3; the clean-up before it is what matters
    assert "Docker is clear for sysbox installation." in proc.stdout, proc.stdout + proc.stderr
    assert "Unknown containers found" not in proc.stdout
    calls = (tmp_path / "root/.stub-docker/calls").read_text().splitlines()
    assert "stop filler_abc" in calls
    assert not [c for c in calls if c.startswith("rm")]  # the provider's stopped containers are kept


def test_install_mode_keeps_a_default_job_that_was_already_stopped(tmp_path):
    # the provider stopped it by hand before running setup: it is still kept, and in the list started after setup
    proc = run_script(tmp_path, env={"STUB_SYSBOX_VERSION": "0.6.6", "STUB_ALL_CONTAINERS": "aaa filler_abc\nbbb old_one"})
    assert "Docker is clear for sysbox installation." in proc.stdout, proc.stdout + proc.stderr
    calls = (tmp_path / "root/.stub-docker/calls").read_text().splitlines()
    assert "stop filler_abc" in calls
    assert not [c for c in calls if c.startswith("rm")]


def test_install_stops_before_it_touches_a_container_when_sysbox_is_held(tmp_path):
    apt_mark = _bin_dir(tmp_path, with_jq=False) / "apt-mark"
    apt_mark.write_text('#!/bin/bash\n[ "$1" = showhold ] && printf "nvidia-driver-580\\nsysbox-ce\\n"\n')
    apt_mark.chmod(0o755)
    proc = run_script(tmp_path, env={"STUB_SYSBOX_VERSION": "0.6.6", "STUB_RUNNING": "filler_abc"})
    assert proc.returncode == 1
    assert "sudo apt-mark unhold sysbox-ce" in proc.stdout + proc.stderr
    assert not [c for c in _docker_calls(tmp_path) if c.startswith("stop")]


@pytest.mark.parametrize(
    ("locked_at", "error"),
    [   # apt 2.4 and 2.8 after the wait: dpkg's frontend lock, then its database lock
        ("check", "Unable to acquire the dpkg frontend lock (/var/lib/dpkg/lock-frontend), is another process using it?"),
        ("install", "Unable to lock the administration directory (/var/lib/dpkg/), is another process using it?"),
    ],
)
def test_install_waits_for_another_apt_once_and_before_it_touches_a_container(tmp_path, locked_at, error):
    stubs = _bin_dir(tmp_path, with_jq=False)
    (stubs / "mktemp").symlink_to(shutil.which("mktemp"))
    apt_get = stubs / "apt-get"
    apt_get.write_text(
        f'#!/bin/bash\necho "$1" >> "{tmp_path}/apt-calls"\n[ "$1" = {locked_at} ] || exit 0\n'
        f'echo "E: {error}"\nexit 100\n'
    )
    apt_get.chmod(0o755)
    proc = run_script(
        tmp_path,
        env={"STUB_SYSBOX_VERSION": "0.6.6", "STUB_RUNNING": "filler_abc", "STUB_ALL_CONTAINERS": "aaa filler_abc", "APT_ROOT": str(tmp_path / "root")},
        files={"etc/apt/sources.list.d/nvidia.list": "deb https://nvidia.github.io/libnvidia-container/stable/deb/amd64 /\n"},
    )
    assert proc.returncode == 1
    assert error in proc.stdout, proc.stdout + proc.stderr
    apt_calls = (tmp_path / "apt-calls").read_text().split()
    stopped = [c for c in _docker_calls(tmp_path) if c.startswith("stop")]
    if locked_at == "check":
        assert apt_calls == ["check"]
        assert "Nothing was changed." in proc.stdout
        assert not stopped
    else:  # another apt took the lock in between: no second try, which would wait as long again
        assert apt_calls == ["check", "update", "install"]


def test_install_goes_on_when_the_package_lists_cannot_all_be_read(tmp_path):
    stubs = _bin_dir(tmp_path, with_jq=False)
    (stubs / "mktemp").symlink_to(shutil.which("mktemp"))
    apt_get = stubs / "apt-get"
    apt_get.write_text('#!/bin/bash\n[ "$1" = update ] || exit 0\necho "E: The repository does not have a Release file."\nexit 100\n')
    apt_get.chmod(0o755)
    proc = run_script(
        tmp_path,
        env={"STUB_SYSBOX_VERSION": "0.6.6", "APT_ROOT": str(tmp_path / "root")},
        files={"etc/apt/sources.list.d/nvidia.list": "deb https://nvidia.github.io/libnvidia-container/stable/deb/amd64 /\n"},
    )
    assert "Went on with the package lists apt could read." in proc.stdout, proc.stdout + proc.stderr
    assert "Downloading sysbox" in proc.stdout


def test_install_keeps_a_held_toolkit_and_goes_on(tmp_path):
    # the docs tell providers to `apt-mark hold` nvidia-*; apt then refuses to upgrade the toolkit
    stubs = _bin_dir(tmp_path, with_jq=False)
    (stubs / "mktemp").symlink_to(shutil.which("mktemp"))
    apt_get = stubs / "apt-get"
    apt_get.write_text(
        '#!/bin/bash\n[ "$1" = update ] || [[ " $* " = *" --no-upgrade "* ]] && exit 0\n'
        'echo "E: Held packages were changed and -y was used without --allow-change-held-packages."\nexit 100\n'
    )
    apt_get.chmod(0o755)
    proc = run_script(
        tmp_path,
        env={"STUB_SYSBOX_VERSION": "0.6.6", "APT_ROOT": str(tmp_path / "root")},
        files={"etc/apt/sources.list.d/nvidia.list": "deb https://nvidia.github.io/libnvidia-container/stable/deb/amd64 /\n"},
    )
    assert "Kept the installed versions of these packages." in proc.stdout, proc.stdout + proc.stderr
    assert "Downloading sysbox" in proc.stdout


def test_install_mode_loads_the_iptables_modules_itself(tmp_path):
    proc = run_script(tmp_path, files={"proc/modules": "nf_tables 311296 0\n"})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Loaded the iptables modules (ip_tables iptable_nat iptable_filter) and made them load at boot." in proc.stdout
    assert "The preflight printed" not in proc.stdout
    conf = tmp_path / "root" / "etc" / "modules-load.d" / "lium-iptables.conf"
    assert conf.read_text() == "ip_tables\niptable_nat\niptable_filter\n"


TOOLKIT_CONFIG = "etc/nvidia-container-runtime/config.toml"
CDI_MODE_CONFIG = '[nvidia-container-runtime]\nlog-level = "info"\nmode = "{}"\n\n[nvidia-container-runtime.modes.cdi]\ndefault-kind = "nvidia.com/gpu"\n'


@pytest.mark.parametrize("mode", ["cdi", "jit-cdi"])
def test_install_mode_takes_the_nvidia_toolkit_out_of_cdi_mode(tmp_path, mode):
    # in that mode the toolkit refuses --gpus, so the script's own GPU test and every validator check failed
    proc = run_script(tmp_path, files={TOOLKIT_CONFIG: CDI_MODE_CONFIG.format(mode)})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Set the NVIDIA container toolkit back from CDI mode" in proc.stdout
    assert "The preflight printed" not in proc.stdout
    assert (tmp_path / "root" / TOOLKIT_CONFIG).read_text() == CDI_MODE_CONFIG.format("auto")


@pytest.mark.parametrize(("mode", "fixes"), [("cdi", 1), ("auto", 0), ("legacy", 0)])
def test_check_names_the_cdi_mode_and_changes_nothing(tmp_path, mode, fixes):
    config = CDI_MODE_CONFIG.format(mode)
    rc, out, fix = run_check(tmp_path, "check_nvidia_toolkit", files={TOOLKIT_CONFIG: config})
    assert (rc, fix) == (fixes, fixes), out
    assert ("toolkit is in CDI mode" in out) == bool(fixes)
    assert (tmp_path / "root" / TOOLKIT_CONFIG).read_text() == config


@pytest.mark.parametrize(
    ("error", "hinted"),
    [
        ('docker: Error response from daemon: OCI runtime create failed: namespace {"time" ""} does not exist', True),
        ("nvidia-container-cli: initialization error: load library failed: libnvidia-ml.so.1: cannot open", False),
    ],
)
def test_the_docker_28_hint_shows_only_for_the_time_namespace_error(tmp_path, error, hinted):
    _, out, _ = run_check(
        tmp_path, 'time_namespace_hint "$VERIFY_OUT"', env={"STUB_DOCKER_VERSION": "29.9.2", "VERIFY_OUT": error}
    )
    assert ("downgrade the daemon to Docker 28.x" in out) is hinted


# ── failure diagnostics (the block printed when the verify container does not start) ─────────




def test_aarch64_host_passes_the_arch_check(tmp_path):
    # GB300 / Grace: nestybox ships an arm64 .deb, so aarch64 is no longer a blocking FIX
    proc = run_script(tmp_path, "--check", env={"STUB_ARCH": "aarch64"})
    assert "PASS Architecture aarch64." in proc.stdout


def test_aarch64_install_never_installs_the_x86_only_plugin(tmp_path):
    # the pinned legacy plugin is an x86 binary (exec format error on GB10) and no arm64 build is published yet
    proc = run_script(tmp_path, env={"STUB_ARCH": "aarch64", "STUB_VLOOPBACK": "absent"})
    assert "vloopback: skipped on aarch64" in proc.stdout
    assert "The validator installs the arm64 build of vloopback:v3" in proc.stdout
    assert not [call for call in _docker_calls(tmp_path) if call.startswith("plugin install")]


def test_aarch64_check_skips_the_x86_only_plugin(tmp_path):
    rc, out, fixes = run_check(tmp_path, "check_vloopback", env={"STUB_ARCH": "aarch64", "STUB_VLOOPBACK": "absent"})
    assert (rc, fixes) == (0, 0)
    assert "SKIP vloopback volumes — the pinned plugin is x86-only" in out


# ── ports ────────────────────────────────────────────────────────────────────


def test_piped_without_an_env_a_busy_default_port_is_a_note_not_a_fix(tmp_path):
    # piped from curl there is no .env, so 8080 is only assumed; the provider may run the executor on another port
    rc, out, fix_count = run_check(tmp_path, "check_ports", env={"STUB_BUSY_PORT": "8080", "STUB_BUSY_PROC": "python3"})
    assert fix_count == 0
    assert "TCP 8080 (default executor port, assumed: no .env found) is in use" in out
    assert "EXECUTOR_PORT=<port>" in out


def test_piped_from_the_executor_directory_checks_the_env_port(tmp_path):
    (tmp_path / ".env").write_text("EXTERNAL_PORT=9000\nSSH_PORT=2300\n")
    rc, out, fix_count = run_check(tmp_path, "check_ports", env={"STUB_BUSY_PORT": "9000", "STUB_BUSY_PROC": "python3"})
    assert fix_count == 1
    assert "TCP 9000 (executor port) is already in use" in out


def test_an_explicit_port_in_use_is_still_a_fix(tmp_path):
    rc, out, fix_count = run_check(
        tmp_path, "check_ports", env={"EXECUTOR_PORT": "8080", "STUB_BUSY_PORT": "8080", "STUB_BUSY_PROC": "python3"}
    )
    assert fix_count == 1
    assert "TCP 8080 (executor port) is already in use" in out


# ── sysbox network settings before the .deb ─────────────────────────────────

# the .deb's config script greps daemon.json line by line for these two keys
SYSBOX_NET_KEYS = re.compile(r'^ +"bip": "[0-9.]+.*"', re.M), re.compile(r'^ +"default-address-pools"', re.M)


# TEST-NET stand-ins for the subnets setup reads from the .deb's postinst
SEED = "seed_sysbox_network_config 192.0.2.1/24 198.51.100.0/24"


def _daemon_json(tmp_path: Path) -> str:
    return (tmp_path / "root/etc/docker/daemon.json").read_text()


def test_seed_writes_sysbox_network_settings_when_a_stopped_container_exists(tmp_path):
    # without them the .deb's config script exits 1 on a host with any container, before anything is installed
    result = run_check(
        tmp_path, SEED, env={"STUB_ALL_CONTAINERS": "aaa old_one"}, with_jq=True
    )
    assert result.rc == 0, result.output
    text = _daemon_json(tmp_path)
    assert all(key.search(text) for key in SYSBOX_NET_KEYS), text


def test_seed_keeps_the_provider_settings_and_indents_a_one_line_file(tmp_path):
    result = run_check(
        tmp_path,
        SEED,
        env={"STUB_ALL_CONTAINERS": "aaa old_one"},
        files={"etc/docker/daemon.json": '{"data-root":"/data/docker","bip":"203.0.113.1/24"}'},
        with_jq=True,
    )
    assert result.rc == 0, result.output
    text = _daemon_json(tmp_path)
    assert all(key.search(text) for key in SYSBOX_NET_KEYS), text
    assert '"bip": "203.0.113.1/24"' in text and '"data-root": "/data/docker"' in text


def test_seed_leaves_daemon_json_alone_without_containers(tmp_path):
    # sysbox configures and restarts Docker itself when no container exists
    result = run_check(tmp_path, SEED, with_jq=True)
    assert result.rc == 0, result.output
    assert not (tmp_path / "root/etc/docker/daemon.json").exists()


# (a local network, one partly local, bip and pool the setup writes)
@pytest.mark.parametrize(
    ("local", "part", "bip", "pool"),
    [
        (r"192\.0", "", "172.31.2.1/24", "198.51.100.0/24"),
        (r"198\.51", "", "192.0.2.1/24", "172.31.100.0/24"),
        (r"192\.0|198\.51", r"172\.31", "172.30.2.1/24", "172.29.100.0/24"),
    ],
    ids=["bip_taken", "pool_taken", "both_taken_and_part_of_the_first_free_one"],
)
def test_seed_takes_a_free_subnet_when_the_sysbox_one_is_a_local_network(tmp_path, local, part, bip, pool):
    result = run_check(
        tmp_path,
        SEED,
        env={"STUB_ALL_CONTAINERS": "aaa old_one", "STUB_IP_LOCAL": local, "STUB_IP_PART": part},
        with_jq=True,
    )
    assert result.rc == 0, result.output
    text = _daemon_json(tmp_path)
    assert all(key.search(text) for key in SYSBOX_NET_KEYS), text
    config = json.loads(text)
    assert (config["bip"], config["default-address-pools"]) == (bip, [{"base": pool, "size": 24}])


@pytest.mark.parametrize(
    ("local", "owner", "added"),
    [
        (r"192\.0", {"default-address-pools": [{"base": "172.31.0.0/16", "size": 24}]}, {"bip": "172.30.2.1/24"}),
        (r"192\.0|198\.51", {"bip": "203.0.113.1/24"}, {"default-address-pools": [{"base": "172.31.100.0/24", "size": 24}]}),
    ],
)
def test_seed_chooses_only_the_missing_subnet_outside_the_owner_ranges(tmp_path, local, owner, added):
    env = {"STUB_ALL_CONTAINERS": "aaa old_one", "STUB_IP_LOCAL": local}
    files = {"etc/docker/daemon.json": json.dumps(owner)}
    result = run_check(tmp_path, SEED, env=env, files=files, with_jq=True)
    assert result.rc == 0, result.output
    assert json.loads(_daemon_json(tmp_path)) == {**owner, **added}


@pytest.mark.parametrize(
    "default",
    [
        "default proto static \\\tnexthop via 192.0.2.1 dev eth0 weight 1 \\\tnexthop via 192.0.3.1 dev eth1 weight 1",
        "default dev eth0 scope link",
        "default via 192.0.2.1 dev eth0\ndefault via 192.0.3.1 dev eth1 table 100",
        "default via 192.0.2.1 dev eth0\n0.0.0.0/1 via 192.0.3.1 dev tun0\n128.0.0.0/1 via 192.0.3.1 dev tun0",
    ],
    ids=["two_gateways", "no_gateway", "policy_table", "vpn_halves"],
)
def test_seed_takes_the_sysbox_subnets_whatever_the_default_route_looks_like(tmp_path, default):
    env = {"STUB_ALL_CONTAINERS": "aaa old_one", "STUB_DEFAULT_ROUTE": default}
    result = run_check(tmp_path, SEED, env=env, with_jq=True)
    assert result.rc == 0, result.output
    config = json.loads(_daemon_json(tmp_path))
    assert (config["bip"], config["default-address-pools"]) == ("192.0.2.1/24", [{"base": "198.51.100.0/24", "size": 24}])


@pytest.mark.parametrize(
    ("env", "reason"),
    [({"STUB_IP_LOCAL": r"[0-9]"}, "172.31.0.0/16 dev br0 proto kernel scope link"), ({"STUB_IP_FAILS": "1"}, "routes not read")],
)
def test_seed_stops_when_no_subnet_is_free(tmp_path, env, reason):
    result = run_check(
        tmp_path,
        SEED,
        env={"STUB_ALL_CONTAINERS": "aaa old_one", **env},
        files={"etc/docker/daemon.json": "{}"},
        with_jq=True,
    )
    assert result.rc == 1
    assert f"No free subnet for Docker ({reason})" in result.output
    assert _daemon_json(tmp_path) == "{}"


def test_seed_names_a_blocking_route_when_the_highest_subnet_is_reserved(tmp_path):
    owner = '{"default-address-pools": [{"base": "172.31.0.0/16", "size": 24}]}'
    result = run_check(
        tmp_path,
        SEED,
        env={"STUB_ALL_CONTAINERS": "aaa old_one", "STUB_IP_LOCAL": r"192\.0|172\.(1[6-9]|2[0-9]|30)\."},
        files={"etc/docker/daemon.json": owner},
        with_jq=True,
    )
    assert result.rc == 1
    assert "No free subnet for Docker (172.30.0.0/16 dev br0 proto kernel scope link)" in result.output
    assert _daemon_json(tmp_path) == owner
