#!/bin/bash
set -e

# Lium Executor — Sysbox Setup
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/Datura-ai/lium-io/main/neurons/executor/nvidia_docker_sysbox_setup.sh | sudo bash
#   or: cd lium-io/neurons/executor && sudo bash nvidia_docker_sysbox_setup.sh
#   sudo bash nvidia_docker_sysbox_setup.sh --check   only the preflight, one PASS/FIX line per requirement; exit 1 on any FIX
#   sudo bash nvidia_docker_sysbox_setup.sh --install-layer-reset   only (re)install the boot-time layer reset (validators run it)
#   sudo bash nvidia_docker_sysbox_setup.sh --remove-layer-reset    only take the boot-time layer reset out (validators run it)
#   sudo bash nvidia_docker_sysbox_setup.sh --upgrade-sysbox        the install, unattended, on a host whose Sysbox is older (validators run it)
# After sysbox works, install mode also sets up the vloopback volume plugin (pinned by digest,
# DATA_DIR=<Docker data-root>/loopback) and mounts a 1 GB test volume into a sysbox container; the run exits 1
# with a doc link when that fails.
# Env:
#   SYSBOX_SKIP_KERNEL_CHECK=1  install even when the ID-mapped mounts check rejects the host
#   EXECUTOR_PORT / SSH_PORT    the ports the preflight checks (else neurons/executor/.env next to this script or under
#                               the current directory, else 8080 / 2200, assumed: a busy assumed port is a note, not a FIX)
#   SYSBOX_SETUP_HOST_ROOT      test-only: prefix for the host files the preflight reads (/proc/modules, /etc/os-release, ...)

# 0.7.1 (DAH-3833): 0.6.6 cannot start an image with 44+ layers under Docker 29's containerd image store,
# and 0.7.0 brings the runc container-escape fixes (CVE-2025-52565, CVE-2025-52881)
SYSBOX_VERSION="0.7.2"
# DAH-6804: the boot-time layer reset's version, written into its unit; the validator reinstalls it (--install-layer-reset)
# on Sysbox hosts whose unit is missing or older. Bump it whenever shift_sysbox_layers_back_at_boot's output changes.
# 1 is reserved for units written before this marker. Two open branches must never ship one number: the one merged
# second carries both programs at a number above both (the validator also compares the program itself at equal numbers).
# 7 carries DAH-7354's bundle-journal replay (5) and DAH-7542's empty volume folder clear, 8 the layer swap of DAH-8672,
# 10 undoes the shifts of several failed starts, 11 adds the containers link.
LAYER_RESET_VERSION=11
# DAH-7354: lium-sysbox-runc's version, written into it; the validator installs it (--install-runtime-wrapper) where it is
# missing or older, as SYSBOX_RUNTIME_WRAPPER_INSTALL rolls it out. Bump it whenever install_sysbox_runtime_wrapper's
# output changes.
SYSBOX_RUNTIME_WRAPPER_VERSION=1
# nestybox publishes amd64 and arm64 .debs; arm64 is for GB300 / Grace hosts (check_arch refuses the rest)
case "$(uname -m)" in
    aarch64|arm64) SYSBOX_ARCH=arm64; SYSBOX_SHA="b565c1ae4fbd4df4892e771edf121e4308db5b4699402b45768d00cda52ea2e9" ;;
    *) SYSBOX_ARCH=amd64; SYSBOX_SHA="50cde0e1124c2f028792ca66ab6b3949730ec38768dca1ef93d669802275ddd9" ;;
esac
SYSBOX_DEB_NAME="sysbox-ce_${SYSBOX_VERSION}.linux_${SYSBOX_ARCH}.deb"
SYSBOX_DEB_URL="https://github.com/nestybox/sysbox/releases/download/v${SYSBOX_VERSION}/${SYSBOX_DEB_NAME}"
VERIFY_IMAGE="daturaai/compute-subnet-executor:latest"
DOWNLOADED_DEB=""
# the validators' old plugin, LEGACY_LOOPBACK_PLUGIN_ALIAS (neurons/validators/src/services/const.py):
# a rental with a disk limit gets a volume from this plugin, mounted into its sysbox container. The plugin runs
# as root with the host's / mounted, so setup installs it by digest: the manifest of :latest (pushed 2019-02-13).
VLOOPBACK_PLUGIN="vloopback"
VLOOPBACK_PLUGIN_IMAGE="ashald/docker-volume-loopback@sha256:caafc80c60c3630812433c6e5ebb4df5ca514333cbec4af6a3a5164c150fd170"
# the image above is x86-only; on aarch64 the validator installs the arm64 build of vloopback:v3 itself
VLOOPBACK_ARM64_SKIP="the pinned plugin is x86-only. The validator installs the arm64 build of vloopback:v3 at the first rental with a disk limit."
VLOOPBACK_DOC_URL="https://github.com/Datura-ai/lium-io/blob/main/neurons/executor/README.md#volume-plugin-vloopback"
VLOOPBACK_INSTALL_TIMEOUT=300
VLOOPBACK_RUN_TIMEOUT=120
VLOOPBACK_CLEANUP_TIMEOUT=30
VLOOPBACK_TEST_NAME=""
# --upgrade-sysbox: nobody is at the keyboard, so every exit starts again what this run stopped
UNATTENDED_UPGRADE=false
EXECUTOR_STOPPED_DIR=""
EXECUTOR_STOPPED_IDS=""
DAEMON_JSON_BACKUP=""
UPGRADE_ATTEMPT_FILE="/var/lib/lium/sysbox-upgrade.attempt"
# one line the validator reads on its next visit: how the last unattended run ended (its stdout goes to the journal)
UPGRADE_OUTCOME_FILE="/var/lib/lium/sysbox-upgrade.outcome"
LAST_STEP=0
LAST_FAIL=""

G='\033[0;32m' Y='\033[1;33m' R='\033[0;31m' B='\033[1;34m' N='\033[0m'
ok()   { echo -e "  ${G}✓${N} $1"; }
warn() { echo -e "  ${Y}!${N} $1"; }
fail() { LAST_FAIL=$1; echo -e "  ${R}✗${N} $1"; }
step() { LAST_STEP=$1; echo -e "\n${B}[$1/$2]${N} $3"; }

# an `if`, not `[ … ] && rm`: under `set -e` the failing test made the EXIT trap end every run
# with status 1, including "Nothing to do." and SUCCESS
cleanup() {
    local rc=$?
    if [ -n "$DOWNLOADED_DEB" ]; then rm -f "$DOWNLOADED_DEB"; fi
    if [ -n "$VLOOPBACK_TEST_NAME" ]; then vloopback_remove_test_objects >/dev/null 2>&1 || true; fi
    if [ "$UNATTENDED_UPGRADE" = true ]; then
        if [ -n "$DAEMON_JSON_BACKUP" ] && ! docker ps >/dev/null 2>&1; then
            # Docker did not come back with the configuration this run wrote: the one it ran with goes back
            if [ -s "$DAEMON_JSON_BACKUP" ]; then
                cp "$DAEMON_JSON_BACKUP" "$(host_path /etc/docker/daemon.json)"
            else
                rm -f "$(host_path /etc/docker/daemon.json)"
            fi
            # a package that stopped mid-configure leaves the old sysbox-mgr running over the new binaries, and no
            # sysbox container starts; nothing of sysbox's runs here, Docker is down
            systemctl restart sysbox >/dev/null 2>&1 || true
            # the failed starts used up systemd's start limit: without the reset this restart is refused as well
            systemctl reset-failed docker >/dev/null 2>&1 || true
            systemctl restart docker >/dev/null 2>&1 || true
            for _ in $(seq 1 30); do docker ps >/dev/null 2>&1 && break; sleep 1; done
        fi
        # shellcheck disable=SC2086  # one name per word
        if [ -n "${filler_list:-}" ]; then docker start $filler_list >/dev/null 2>&1 || true; fi
        # the containers this run stopped start as they were: the runner alone would pull the executor image first
        # shellcheck disable=SC2086  # one id per word
        if [ -n "$EXECUTOR_STOPPED_IDS" ]; then docker start $EXECUTOR_STOPPED_IDS >/dev/null 2>&1 || true; fi
        if [ -n "$EXECUTOR_STOPPED_DIR" ]; then
            docker compose -f "$EXECUTOR_STOPPED_DIR/docker-compose.yml" up -d >/dev/null 2>&1 || true
        fi
        # printable ASCII, one bounded line: the validator puts it into its event as it is
        { printf '%s %s rc=%s step=%s %s' "$SYSBOX_VERSION" "$(date +%s)" "$rc" "$LAST_STEP" "$LAST_FAIL" \
            | tr -cd '\040-\176' | head -c 200 > "$UPGRADE_OUTCOME_FILE"; } 2>/dev/null || true
    fi
}
trap cleanup EXIT

version_ge() {
    # a dotted version string ("29.5.1", "5.15.0-91-generic") against a major/minor floor
    local major minor
    major=${1%%.*} minor=${1#*.} minor=${minor%%.*}
    [ "$major" -gt "$2" ] 2>/dev/null || { [ "$major" -eq "$2" ] && [ "$minor" -ge "$3" ]; } 2>/dev/null
}

docker_server_version() {
    # the DAEMON version — it writes the OCI spec sysbox has to accept, and it can differ from the client
    docker version --format '{{.Server.Version}}' 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1
}

docker_version_ge() { version_ge "$(docker_server_version)" "$1" "$2"; }

version3_ge() {
    # "a.b.c" >= "x.y.z", all three components numeric (driver versions: 580.65.06 vs the validators' minimum)
    awk -v a="$1" -v b="$2" 'BEGIN {
        split(a, x, "."); split(b, y, ".")
        for (i = 1; i <= 3; i++) { if (x[i] + 0 > y[i] + 0) exit 0; if (x[i] + 0 < y[i] + 0) exit 1 }
        exit 0 }'
}

driver_required_version() {
    # the validators' rule (core/nvidia_driver.py): the floor of the lowest listed branch at or above the driver's own,
    # the highest floor above them all, and never below MIN_NVIDIA_DRIVER
    local major=${1%%.*} floor
    for floor in $NVIDIA_DRIVER_BRANCH_FLOORS; do
        [ "${floor%%.*}" -ge "$major" ] && break
    done
    if version3_ge "$floor" "$MIN_NVIDIA_DRIVER"; then echo "$floor"; else echo "$MIN_NVIDIA_DRIVER"; fi
}

kernel_supports_idmapped() {
    # overlayfs over ID-mapped mounts landed in 5.19; without it sysbox falls back to shiftfs
    version_ge "$(uname -r)" 5 19
}

apt_install() {
    # apt's output is kept and shown on failure: with `set -e` a silenced apt-get ended the
    # script after "Installing packages" with nothing on screen (DAH-2768)
    local log
    log=$(mktemp)
    # waits for an unattended-upgrades that holds dpkg; LC_ALL: the reason below is read from English output
    if ! LC_ALL=C apt-get "$@" -o DPkg::Lock::Timeout=300 > "$log" 2>&1; then
        fail "apt-get $* failed:"
        # one line for the outcome file: the first error and the line above it (a .deb's own script says why there),
        # else the last line; without the login a private mirror's address can hold
        LAST_FAIL=$(awk -v action="apt-get $1:" -v failed="$LAST_FAIL" '
            /^(dpkg: error|E:)/ {error = $0; exit}
            NF {prev = $0}
            END {
                if (error) print action, error (prev != "" ? " | " prev : "")
                else print failed (prev != "" ? " " prev : "")
            }' "$log" | sed 's#://[^/@ ]*@#://#g')
        tail -n 20 "$log" | sed 's/^/      /'
        rm -f "$log"
        return 1
    fi
    rm -f "$log"
}

apt_locked() {
    # did the last apt_install fail on another apt's lock? The first text is apt's after a wait, the second without one
    [[ "$LAST_FAIL" = *"is another process using it?"* || "$LAST_FAIL" = *"Could not get lock"* ]]
}

ensure_nvidia_container_toolkit_repo() {
    # nvidia-container-toolkit ships from NVIDIA's apt repository, not Ubuntu's. Drivers installed
    # from the Ubuntu archive or a .run file leave no such repository behind, so add it (NVIDIA's
    # documented sequence) unless any apt source already points at it.
    local root="${APT_ROOT:-}"
    local keyring="$root/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg"
    local list="$root/etc/apt/sources.list.d/nvidia-container-toolkit.list"
    if grep -rqs "nvidia.github.io/libnvidia-container" "$root/etc/apt/sources.list.d/" "$root/etc/apt/sources.list"; then
        ok "NVIDIA container toolkit apt repository already configured."
        return 0
    fi
    # downloads land in a temp file first: in a `curl | gpg` pipeline a failed curl is invisible
    local tmp
    tmp=$(mktemp)
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey -o "$tmp" \
        || { rm -f "$tmp"; fail "Could not fetch the NVIDIA container toolkit signing key (https://nvidia.github.io/libnvidia-container/gpgkey)."; return 1; }
    gpg --dearmor --yes -o "$keyring" "$tmp" \
        || { rm -f "$tmp"; fail "Could not import the NVIDIA container toolkit signing key into $keyring."; return 1; }
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list -o "$tmp" \
        || { rm -f "$tmp"; fail "Could not fetch the NVIDIA container toolkit apt source list."; return 1; }
    sed "s#deb https://#deb [signed-by=$keyring] https://#g" "$tmp" > "$list"
    rm -f "$tmp"
    ok "NVIDIA container toolkit apt repository added."
}

sysbox_idmapped_report() {
    # what sysbox-mgr itself decided this boot: "yes", "no", or empty when unavailable
    journalctl -u sysbox-mgr -b --no-pager 2>/dev/null \
        | grep -o 'Overlayfs on ID-mapped mounts supported by kernel: [a-z]*' \
        | tail -1 | awk '{print $NF}'
}

sysbox_runc_version() {
    # `sysbox-runc --version` prints its name alone on line 1; "version: 0.7.1" is one of the
    # tab-indented lines after it (edition, version, commit, ...), so the first line is never the
    # version. Prints the number; exit 1 when the binary is missing or prints no version.
    sysbox-runc --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1 | grep .
}
daemon_feature_state() {
    # features.<$1> in /etc/docker/daemon.json for the diagnostics: true, false, "not set" (key
    # absent or null), "no daemon.json", or "unreadable" when jq cannot parse the file or is not
    # installed. Written with `if`, not jq's `//`: the alternative operator treats false like
    # null, and false is the value this installer writes.
    local file
    file=$(host_path /etc/docker/daemon.json)
    [ -r "$file" ] || { echo "no daemon.json"; return 0; }
    jq -r --arg k "$1" '.features[$k] | if . == null then "not set" else tostring end' "$file" 2>/dev/null \
        || echo "unreadable (invalid JSON, or jq missing)"
}

# only for that error: a host without its NVIDIA driver on Docker 29.9 was told to downgrade Docker (24 Oct 2026)
time_namespace_hint() {
    docker_version_ge 29 5 && [[ "$1" == *'namespace {"time"'* ]] || return 0
    fail "Docker >= 29.5 puts a time namespace in the OCI spec, which sysbox-runc rejects with"
    fail "  'namespace {\"time\" \"\"} does not exist'. The time-namespaces feature above turns that off;"
    fail "  if the error is still there, downgrade the daemon to Docker 28.x."
}

failure_diagnostics() {
    # what a provider pastes into a ticket when the verify container did not start
    echo "    Docker daemon:       $(docker version --format '{{.Server.Version}}' 2>/dev/null || echo unknown)"
    echo "    Kernel:              $(uname -r)"
    echo "    ID-mapped mounts:    $(sysbox_idmapped_report | grep . || echo 'not reported by sysbox-mgr')"
    echo "    NVIDIA driver:       $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null || echo FAILED)"
    echo "    /proc/driver/nvidia: $(ls /proc/driver/nvidia &>/dev/null && echo exists || echo MISSING)"
    echo "    sysbox-runc:         $(sysbox_runc_version || echo 'not found')"
    echo "    fusermount3:         $(command -v fusermount3 || echo 'MISSING (apt-get install -y fuse3)')"
    echo "    CDI specs:           $(ls /var/run/cdi/nvidia.yaml /etc/cdi/nvidia.yaml 2>/dev/null || echo none)"
    echo "    daemon.json cdi:     $(daemon_feature_state cdi)"
    echo "    daemon.json time-ns: $(daemon_feature_state time-namespaces)"
}

unattended_upgrade_gate() {
    # 1 = nothing to do now. One attempt per pinned version a day: a host that cannot upgrade must not lose its
    # executor to a retry every validator cycle
    local installed attempt quiet=0
    installed=$(sysbox_runc_version || true)
    if [ -z "$installed" ] || version3_ge "$installed" "$SYSBOX_VERSION"; then
        LAST_FAIL="upgrade_skipped not_older"
        echo "$LAST_FAIL"
        return 1
    fi
    attempt=$(cat "$UPGRADE_ATTEMPT_FILE" 2>/dev/null || true)
    if [[ "$attempt" =~ ^([0-9.]+)\ ([0-9]+)$ ]] && [ "${BASH_REMATCH[1]}" = "$SYSBOX_VERSION" ] \
        && [ $(( $(date +%s) - BASH_REMATCH[2] )) -lt 86400 ]; then
        LAST_FAIL="upgrade_skipped attempted_today"
        echo "$LAST_FAIL"
        return 1
    fi
    # the validator launches this from inside its check cycle: stopping the executor under it would fail that cycle
    for _ in $(seq 1 180); do
        if docker ps --format '{{.Names}}' 2>/dev/null | grep -qE '^(container_|lium_storage_check_)'; then
            quiet=0
        else
            quiet=$((quiet + 1))
        fi
        [ "$quiet" -ge 12 ] && break
        sleep 5
    done
    if [ "$quiet" -lt 12 ]; then
        LAST_FAIL="upgrade_skipped validator_busy"
        echo "$LAST_FAIL"
        return 1
    fi
    mkdir -p "$(dirname "$UPGRADE_ATTEMPT_FILE")"
    echo "$SYSBOX_VERSION $(date +%s)" > "$UPGRADE_ATTEMPT_FILE"
}

# Engy's Default Job does not start again after a stop (Docker refuses its model mount), and the stop loses the
# model it serves. .Config.Image: `docker ps` shows an image id once the tag has moved to a newer image
engy_default_job_runs() {
    # shellcheck disable=SC2046  # one id per word
    docker inspect --format '{{.Config.Image}}' $(docker ps -q) 2>/dev/null | grep -q engy-golden-serve
}

abort_on_active_rentals() {
    # a rental blocks every path below, so check before anything that costs the node time or bandwidth;
    # -a: a renter's stopped pod is still a rental
    docker ps -a --filter "name=pod_" --format '{{.Names}}' 2>/dev/null | grep -q . || return 0
    fail "Rentals found (pod_* containers, running or stopped). Cannot proceed."
    docker ps -a --filter "name=pod_" --format "    - {{.Names}} ({{.Status}})" 2>/dev/null
    fail "Check them with: docker ps -a --filter name=pod_"
    exit 1
}

nvidia_hook_symptom() {
    fail "Sysbox then falls back to shiftfs and runs the container rootfs from another path, so the NVIDIA hook fails with:"
    fail "  nvidia-container-cli: mount error: .../merged/proc/driver/nvidia: no such file or directory"
}

fail_no_idmapped() {
    fail "Sysbox reports it cannot use ID-mapped mounts, although kernel $(uname -r) supports them."
    nvidia_hook_symptom
    fail "Usual causes: Docker's data-root sits on a filesystem without ID-map support (ZFS, some btrfs setups),"
    fail "or sysbox-mgr runs with ID-mapped mounts disabled. Check:"
    fail "  docker info --format '{{.Driver}}'   (overlay2 expected)"
    fail "  journalctl -u sysbox-mgr -b | grep -i id-mapped"
}

# ── Preflight ───────────────────────────────────────────
# One PASS / FIX line per requirement, each FIX with the command that fixes it. The host checks
# run before anything is installed: a FIX in what sysbox itself needs (root, architecture, kernel,
# Docker) ends the run with nothing changed; the rest (driver, iptables modules, disk, ports)
# print the fix and the install goes on, because the node cannot be listed at all without
# sysbox. `--check` runs them all plus the checks on what this script installs. Paths under
# SYSBOX_SETUP_HOST_ROOT so tests can point them at a fixture tree; commands are stubbed on PATH.

MIN_NVIDIA_DRIVER="580.65.06"   # validators' MIN_NVIDIA_DRIVER_VERSION: a node below this minimum already fails the listing check
NVIDIA_DRIVER_BRANCH_FLOORS="580.178.04 595.91.07 610.57.04 615.71.09"   # validators' NVIDIA_DRIVER_BRANCH_FLOORS (ascending)
MIN_DISK_TO_VRAM_RATE="1.5"     # validators' MIN_DISK_TO_VRAM_RATE (rental_price.py): idle pay needs total disk >= 1.5x total VRAM
MIN_FREE_STORAGE_GB=100         # VerifyX storage challenge: "Insufficient storage: N GB allocated, 100 GB required"
NODE_IMAGES_GB=30               # what the node's images take once pulled; a 100 GB disk passes the 1.5x rule and still fails VerifyX
PREFLIGHT_PASS=0 PREFLIGHT_FIX=0 PREFLIGHT_SKIP=0

pf_pass() { PREFLIGHT_PASS=$((PREFLIGHT_PASS + 1)); echo -e "  ${G}PASS${N} $1"; }
pf_skip() { PREFLIGHT_SKIP=$((PREFLIGHT_SKIP + 1)); echo -e "  ${Y}SKIP${N} $1"; }
pf_fix() {
    # $1 what is wrong; every further argument is one line of the fix
    PREFLIGHT_FIX=$((PREFLIGHT_FIX + 1))
    PREFLIGHT_FIRST_FIX=${PREFLIGHT_FIRST_FIX:-$1}
    echo -e "  ${R}FIX${N}  $1"
    shift
    local line
    for line in "$@"; do echo "         $line"; done
    return 1
}

host_path() { echo "${SYSBOX_SETUP_HOST_ROOT:-}$1"; }

keep_needrestart_off_the_container_runtime() {
    # an apt upgrade's needrestart restarts services whose libraries changed; restarting sysbox-mgr/sysbox-fs (or Docker)
    # under running pods drops their /proc (sysbox-fs FUSE) and the uid-shift state, and the next container restart
    # leaves the pod's files owned by nobody inside it (sudo and apt break). Restarting nvidia-fabricmanager under pods
    # breaks NVLink multicast in them (CUDA 401). The provider restarts them in a window.
    local dir
    dir=$(host_path /etc/needrestart/conf.d)
    mkdir -p "$dir" && cat > "$dir/lium-container-runtime.conf" <<'NRCONF'
# Lium: never restart the container runtime under running pods; restart it in a maintenance window.
$nrconf{override_rc}->{qr(^sysbox)} = 0;
$nrconf{override_rc}->{qr(^docker)} = 0;
$nrconf{override_rc}->{qr(^containerd)} = 0;
$nrconf{override_rc}->{qr(^nvidia-fabricmanager)} = 0;
$nrconf{override_rc}->{qr(^nvidia-persistenced)} = 0;
NRCONF
}

docker_containerd_address() {
    # the containerd Docker talks to: its --containerd flag, else daemon.json "containerd", else the system containerd
    # when its socket is up (dockerd uses it then); otherwise Docker starts its own containerd, which runs only with it
    local a="" exec="" cfg=""
    [ -z "${SYSBOX_SETUP_HOST_ROOT:-}" ] && exec=$(systemctl show -p ExecStart --value docker 2>/dev/null)
    a=$(grep -o -- '--containerd[= ][^ ;]*' <<<"$exec" | head -1); a=${a#--containerd}; a=${a#[= ]}
    # the daemon.json dockerd reads: its --config-file, else the default
    cfg=$(grep -o -- '--config-file[= ][^ ;]*' <<<"$exec" | head -1); cfg=${cfg#--config-file}; cfg=${cfg#[= ]}
    # python3, not jq: this runs before the installer installs jq
    [ -n "$a" ] || a=$(python3 -Ic 'import json, sys; print(json.load(open(sys.argv[1])).get("containerd") or "")' \
        "$(host_path "${cfg:-/etc/docker/daemon.json}")" 2>/dev/null)
    [ -n "$a" ] || { [ -S "$(host_path /run/containerd/containerd.sock)" ] && a=/run/containerd/containerd.sock; }
    echo "${a:-docker-managed}"  # Docker starts its own: the boot reset runs one on Docker's store itself
}

systemd_quote() {
    # one quoted word of a unit setting: systemd splits an unquoted one at a space ("/srv/docker data") and expands %
    local v=$1
    v=${v//\\/\\\\}; v=${v//\"/\\\"}; v=${v//%/%%}
    printf '"%s"' "$v"
}

systemd_env() {
    printf 'Environment=%s\n' "$(systemd_quote "$1=$2")"
}

layer_reset_step() {
    # names the step an --install-layer-reset stopped at, for its one answer line
    LAYER_RESET_FAILED_STEP=$1
    return 1
}

layer_reset_program() {
    # the boot reset program; also what removal leaves for a pending journal
    cat <<'PY'
#!/usr/bin/python3 -I
# Lium (nvidia_docker_sysbox_setup.sh): shift back the writable layer a sysbox pod kept after an unclean stop, the way
# sysbox's own stop does. Runs at boot before Docker; --dry-run only prints. Setuid bits and file capabilities kept.
import atexit, contextlib, errno, hashlib, itertools, json, os, re, resource, stat, struct, subprocess, sys, time

DRY = "--dry-run" in sys.argv
ROOT = os.environ.get("LIUM_LAYER_RESET_ROOT", "")
RANGE = 65536
# Docker's containerd, taken from its effective settings at install (unit Environment=); "docker-managed" when Docker
# starts its own, which is not up before Docker: then this starts one on Docker's store for the lookup and stops it
ADDRESS = os.environ.get("LIUM_CONTAINERD_ADDRESS", "/run/containerd/containerd.sock")
_socket = None
# mode and file capabilities of each entry of a batch whose chown clears them, written before its chowns, replayed first
JOURNAL = ROOT + "/var/lib/lium-sysbox-layer-reset/pending.jsonl"
SHORT = 4000  # bytes of a path a system call still takes (PATH_MAX is 4096)
BATCH = 512  # entries per journal write: bounds its size and the fsyncs a layer with many files costs
ACLS = ("system.posix_acl_access", "system.posix_acl_default")
# set on tmpfs each time Docker starts (unit drop-in): a reset belongs only before Docker's first start of a boot
STARTED = ROOT + "/run/lium-docker-started"


def data_root():
    if os.environ.get("LIUM_DOCKER_DATA_ROOT"):
        return ROOT + os.environ["LIUM_DOCKER_DATA_ROOT"]
    # only a missing or unparsable file means Docker's default (Docker itself would not start on an unparsable one);
    # any other read error fails the reset rather than scan the wrong root and succeed
    try:
        return ROOT + json.load(open(ROOT + "/etc/docker/daemon.json")).get("data-root", "/var/lib/docker")
    except (FileNotFoundError, ValueError):
        return ROOT + "/var/lib/docker"


def containerd_socket():
    global _socket
    if _socket is None:
        _socket = ROOT + ADDRESS
        if ADDRESS == "docker-managed" and docker_running():
            _socket = ROOT + "/var/run/docker/containerd/containerd.sock"  # a dry run: Docker's own is up, never a second
        elif ADDRESS == "docker-managed":
            # the store Docker's own containerd keeps under its data-root; containerd restarts no container by itself
            state = ROOT + "/run/lium-sysbox-layer-reset"
            _socket = state + "/containerd.sock"
            proc = subprocess.Popen(["containerd", "--config", "/dev/null", "--root", data_root() + "/containerd/daemon",
                                     "--state", state + "/state", "--address", _socket],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            atexit.register(lambda: (proc.terminate(), proc.wait(30)))
        deadline = time.monotonic() + 60
        while not os.path.exists(_socket) and time.monotonic() < deadline:
            time.sleep(1)  # ordered after containerd.service; a socket from another unit may come up later
    return _socket


def containerd_upper(cid):
    # Docker 29's containerd image store: the container's snapshot (key = container id, namespace moby) holds the
    # writable layer; containerd answers before Docker starts any container
    # a lookup that fails (no ctr, timeout, containerd down) fails the reset, so Docker stays down and the next boot
    # retries; only a snapshot containerd says is missing is skipped
    try:
        r = subprocess.run(["ctr", "--address", containerd_socket(), "-n", "moby", "snapshots",
                            "--snapshotter", "overlayfs", "mounts", "/", cid],
                           capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        sys.exit(f"ctr could not read the snapshot of {cid[:12]}: {e}")
    if r.returncode != 0:
        if "not found" in r.stderr:
            return None
        sys.exit(f"ctr could not read the snapshot of {cid[:12]} (exit {r.returncode}): {r.stderr.strip()[-300:]}")
    m = re.search(r"upperdir=([^,\n]+)", r.stdout)  # ctr prints the options verbatim: a space is part of the path
    return ROOT + m.group(1) if m else None


def docker_running():
    try:
        os.kill(int(open(ROOT + "/var/run/docker.pid").read()), 0)
        return True
    except (FileNotFoundError, ProcessLookupError, ValueError):
        return False  # no pid file, a stale pid, or an empty file: Docker is not running


def back(i, base):
    start, count = base
    # every failed Sysbox start adds start once more to an entry it finds shifted, so it can lie at 2, 3, ... times start;
    # only where the range is one slice: elsewhere such an owner can be another slice's
    if count == RANGE and i >= start and i % start < RANGE:
        return i % start
    return i - start if start <= i < start + RANGE else i


def subid(name):
    # the host id range sysbox maps pods into: the "sysbox:start:count" line of /etc/subuid or /etc/subgid
    try:
        lines = open(ROOT + name).read().splitlines()
    except FileNotFoundError:
        return None  # no sysbox range at all; any other read error fails the reset (Docker stays down, next boot retries)
    for line in lines:
        parts = line.strip().split(":")
        if len(parts) == 3 and parts[0] == "sysbox" and parts[1].isdigit() and parts[2].isdigit():
            return int(parts[1]), int(parts[2])
    return None


def pod_base(i, ids):
    # the start of the RANGE-sized slice of sysbox's range that id i falls in; None outside it (not shifted)
    start, count = ids
    if count == RANGE and i % start < RANGE and i >= start:
        return start  # the only slice, shifted once or more often
    return start + (i - start) // RANGE * RANGE if start <= i < start + count else None


@contextlib.contextmanager
def reach(path):
    # a renter's path can pass PATH_MAX on the host: its folders are then opened piece by piece, the rest goes by /proc
    fds = []
    try:
        while len(os.fsencode(path)) > SHORT:
            cut = path.rindex("/", 0, SHORT // 4)  # a character is at most 4 bytes
            fds.append(os.open(path[:cut], os.O_PATH | os.O_DIRECTORY))
            path = f"/proc/self/fd/{fds[-1]}{path[cut:]}"
        yield path
    finally:
        for fd in fds:
            os.close(fd)


def xattr(path, name):
    # None only when the attribute is absent or the filesystem has none; any other read error must stop the reset
    # before a chown drops what could not be read
    try:
        return os.getxattr(path, name, follow_symlinks=False)
    except OSError as e:
        if e.errno in (errno.ENODATA, errno.ENOTSUP, errno.EOPNOTSUPP):
            return None
        raise


def shift_acls(path, base):
    # named user/group entries of a POSIX ACL (version 2, then tag u16, perm u16, id u32 each) carry ids too
    n = 0
    for name in ACLS:
        raw = xattr(path, name)
        if raw is None:
            continue
        out = bytearray(raw)
        for off in range(4, len(raw) - 7, 8):
            tag, perm, qid = struct.unpack_from("<HHI", raw, off)
            if tag in (0x02, 0x08):  # ACL_USER, ACL_GROUP
                struct.pack_into("<HHI", out, off, tag, perm, back(qid, base[0] if tag == 0x02 else base[1]))
        if out != raw:
            n = 1
            if not DRY:
                os.setxattr(path, name, bytes(out), follow_symlinks=False)
    return n


def journal(entries):
    # one fsync per batch, and the file never holds more than one batch: its size stays bounded by BATCH paths
    os.makedirs(os.path.dirname(JOURNAL), exist_ok=True)
    with open(JOURNAL, "w") as f:
        f.write("".join(json.dumps(e) + "\n" for e in entries))
        f.flush()
        os.fsync(f.fileno())
    d = os.open(os.path.dirname(JOURNAL), os.O_RDONLY)
    try:
        os.fsync(d)  # the journal's own directory entry is durable before any chown
    finally:
        os.close(d)


def restore(e):
    p = e["p"]
    # Docker may have run since the journal was written: never follow a path a pod replaced with a link
    if os.path.realpath(p) != p or stat.S_ISLNK(os.lstat(p).st_mode):
        print(f"skipped ...{p[-80:]}: replaced since journaled", file=sys.stderr, flush=True)
        return
    os.chmod(p, e["m"])
    if e["c"]:
        os.setxattr(e["p"], "security.capability", bytes.fromhex(e["c"]), follow_symlinks=False)


def replay_journal():
    # a run cut off between a chown and the mode/capability restore left them stripped: restore them first
    try:
        lines = open(JOURNAL).read().splitlines()
    except FileNotFoundError:
        return
    if DRY:  # a dry run writes nothing: no mode or capability restored, the journal kept
        print(f"would restore {len(lines)} journaled entries; journal kept", flush=True)
        return
    for line in lines:
        try:
            e = json.loads(line)
        except ValueError:
            continue  # torn while written: its batch had not reached any chown yet
        try:
            restore(e)
        except FileNotFoundError:
            pass  # gone with its container
        # any other error fails the unit with the journal kept, so Docker stays down and the next boot retries
    os.sync()  # restored metadata is on disk before the journal that describes it goes
    os.remove(JOURNAL)


def shift_batch(paths, base):
    n = 0
    todo = []
    for path in paths:
        with reach(path) as p:
            st = os.lstat(p)
            link = stat.S_ISLNK(st.st_mode)
            changed = 0 if link else shift_acls(p, base)
            uid, gid = back(st.st_uid, base[0]), back(st.st_gid, base[1])
            if (uid, gid) != (st.st_uid, st.st_gid):
                changed = 1
                if not DRY:
                    caps = None if link else xattr(p, "security.capability")
                    todo.append((path, uid, gid, link, stat.S_IMODE(st.st_mode), caps))
        n += changed
    # journaled resolved (Docker is down now), so replay's check holds for a data root behind a link and for layers
    # outside it (containerd's image store)
    entries = [{"p": os.path.realpath(p), "m": m, "c": c.hex() if c else None}
               for p, _, _, link, m, c in todo if not link and (c or m & (stat.S_ISUID | stat.S_ISGID))]
    # shortcut: restore() cannot check a longer path for links, so a power cut in this batch loses that file's setuid bit
    entries = [e for e in entries if len(os.fsencode(e["p"])) <= SHORT]
    if entries:
        journal(entries)
    for path, uid, gid, link, mode, caps in todo:
        with reach(path) as p:
            os.lchown(p, uid, gid)
            if not link:
                os.chmod(p, mode)  # chown clears setuid/setgid
                if caps:
                    os.setxattr(p, "security.capability", caps, follow_symlinks=False)
    if entries:
        os.sync()  # the batch's restored metadata is on disk before its journal goes
        os.remove(JOURNAL)
    return n


def started_at(d, cid):
    # when Docker last started the container; None when unreadable (then no walk is resumed)
    try:
        return json.load(open(f"{d}/containers/{cid}/config.v2.json"))["State"]["StartedAt"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def resume_point(cursor, key):
    # how far an earlier, cut-off run walked this layer: (entries done, the last of them), or (0, None) to walk it whole.
    # Only a pod started since can change its layer (Docker is down while this runs): a new StartedAt drops the point
    try:
        saved = json.load(open(cursor))
        if key["started"] and all(saved[k] == v for k, v in key.items()):
            return saved["n"], saved["last"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return 0, None


def save_point(cursor, key, n, last):
    # written after its batch is done, so it never claims more than was shifted; a torn file reads as no point
    os.makedirs(os.path.dirname(cursor), exist_ok=True)  # a batch with nothing journaled never made it
    os.sync()  # the batch's chowns are on disk before a point that says they are done
    tmp = cursor + ".tmp"
    with open(tmp, "w") as f:
        json.dump({**key, "n": n, "last": last}, f)
    os.replace(tmp, cursor)


def walk(top):
    # every entry under top, a directory before its contents. One open directory per level, read entry by entry:
    # memory stays at the depth, however many entries a directory holds, and no recursion (os.walk before Python 3.12
    # recursed once per level). Unchanged directories list in the same order, which resume_point relies on
    dirs = []
    hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))  # the usual 1024 ends a tree deeper than that

    def enter(path):
        with reach(path) as p:
            dirs.append((path, os.scandir(p)))

    enter(top)
    try:
        while dirs:
            path, it = dirs[-1]
            entry = next(it, None)
            if entry is None:
                dirs.pop()[1].close()
                continue
            path += "/" + entry.name
            yield path
            if entry.is_dir(follow_symlinks=False):
                enter(path)
    finally:
        for _, it in dirs:
            it.close()


# a pod's named volume, or the anonymous 64-hex volume Docker names for a storage-limited pod's inner Docker data dir
VOLUME_DIR = re.compile(r"volume_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[0-9a-f]{64}")


def clear_empty_volume_dirs(d):
    # DAH-7542: an unclean stop leaves a pod volume's empty mount folder in the volume plugin's propagated-mount dir,
    # and the older plugin builds refuse to create it again, so Docker's restart of the pod at boot fails. Before
    # Docker nothing is mounted there, so an empty folder is only that leftover; rmdir never removes one with content.
    # A read error here is logged and skipped, never fatal: the layer reset after it must still run.
    try:
        tops = sorted(f"{e.path}/propagated-mount" for e in os.scandir(f"{d}/plugins") if e.is_dir(follow_symlinks=False))
    except FileNotFoundError:
        return
    except OSError as e:
        print(f"could not list volume plugins: {e}", file=sys.stderr, flush=True)
        return
    for top in tops:
        try:
            names = sorted(e.name for e in os.scandir(top) if VOLUME_DIR.fullmatch(e.name))
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError as e:
            print(f"could not list volume folders of a plugin: {e}", file=sys.stderr, flush=True)
            continue
        for name in names:
            path = f"{top}/{name}"
            if os.path.islink(path) or not os.path.isdir(path) or os.path.ismount(path):
                continue
            if DRY:
                try:
                    empty = not os.listdir(path)
                except OSError:
                    empty = False
                if empty:
                    print(f"would remove empty volume folder {name}", flush=True)
                continue
            try:
                os.rmdir(path)
            except OSError as e:
                if e.errno not in (errno.ENOTEMPTY, errno.EEXIST, errno.ENOENT, errno.EBUSY):
                    print(f"could not remove volume folder {name}: {e}", file=sys.stderr, flush=True)
                continue
            print(f"removed empty volume folder {name}", flush=True)


def shift_layer(upper, base):
    # the --bundle mode's whole walk of one layer (a create's walk is never resumed); returns the entries changed
    n, batch = 0, []
    entries = walk(upper)
    try:
        for path in entries:
            batch.append(path)
            if len(batch) >= BATCH:
                n += shift_batch(batch, base)
                batch = []
    finally:
        entries.close()
    batch.append(upper)  # last: its owner marks the layer done, so a cut-off run is redone next time
    return n + shift_batch(batch, base)


def replay_bundle_journals():
    # the --bundle mode's per-layer journals (DAH-7354): a create's shift cut off by a power loss is restored here too,
    # before the walk below, which would skip an entry already chowned back with its setuid bit or capability stripped
    global JOURNAL
    boot_journal = JOURNAL
    try:
        names = sorted(e.name for e in os.scandir(os.path.dirname(boot_journal)))
    except FileNotFoundError:
        names = []
    try:
        for name in names:
            if name.startswith("pending-") and name.endswith(".jsonl"):
                JOURNAL = os.path.dirname(boot_journal) + "/" + name
                replay_journal()
    finally:
        JOURNAL = boot_journal


def main():
    # a running pod's layer is shifted on purpose: only act while Docker is down, before it starts any pod
    if docker_running() and not DRY:
        sys.exit("Docker is running; not touching any layer")
    if "--replay-only" in sys.argv:
        replay_journal()  # offline recovery of the journal --remove-layer-reset kept
        return
    if os.path.exists(STARTED) and not DRY:
        print("Docker already ran this boot (its pods may still run under live-restore); nothing to reset", flush=True)
        return
    if not DRY:
        replay_journal()
        replay_bundle_journals()
    clear_empty_volume_dirs(data_root())
    uids, gids = subid("/etc/subuid"), subid("/etc/subgid")
    if not uids or not gids:
        print("no sysbox range in /etc/subuid or /etc/subgid; nothing to reset", flush=True)
        return
    d = data_root()
    # only an input that is not there is skipped: a read error (EIO) fails the unit, so Docker stays down and never
    # starts a pod whose layer was left shifted. Not glob: it swallows a directory read error into "no containers".
    try:
        cids = sorted(e.name for e in os.scandir(f"{d}/containers"))
    except FileNotFoundError:
        cids = []
    for cid in cids:
        hc = f"{d}/containers/{cid}/hostconfig.json"
        try:
            if json.load(open(hc)).get("Runtime") != "sysbox-runc":
                continue
        except FileNotFoundError:
            continue  # no hostconfig (yet), or removed since the listing
        except ValueError:
            continue  # unparsable: Docker does not load such a container either
        try:
            upper = f"{d}/overlay2/" + open(f"{d}/image/overlay2/layerdb/mounts/{cid}/mount-id").read().strip() + "/diff"
        except FileNotFoundError:
            upper = containerd_upper(cid)  # not in the overlay2 store: the containerd image store holds it
        try:
            # not os.path.isdir: it turns a read error into "no layer"
            is_dir = bool(upper) and stat.S_ISDIR(os.stat(upper).st_mode)
        except FileNotFoundError:
            is_dir = False
        if not is_dir:
            print(f"no writable layer found for sysbox container {cid[:12]}", file=sys.stderr, flush=True)
            continue
        # shifted = the top's owner lies in sysbox's range; the pod's slice comes from that range, not from the owner
        # itself, which a renter's `chown 1000 /` moves (a top outside the range is unshifted, or already done)
        top = os.lstat(upper)
        bu = pod_base(top.st_uid, uids)
        if bu is None:
            continue
        base = ((bu, uids[1]), (pod_base(top.st_gid, gids) or gids[0] + (bu - uids[0]), gids[1]))
        n = 0
        # a walk cut off with no start of the pod since (a power loss mid-walk, or Docker not starting it) resumes where
        # it stopped. Once Docker started the pod (after a timeout, Docker starts anyway), sysbox re-shifted its layer:
        # the point no longer says which entries are done, so the layer is walked whole again
        cursor = f"{os.path.dirname(JOURNAL)}/walk-{cid}.json"
        key = {"upper": upper, "started": started_at(d, cid)}
        skip, last = resume_point(cursor, key)
        while True:
            seen, batch, same = 0, [], True
            entries = walk(upper)
            for path in entries:
                seen += 1
                if seen < skip:
                    continue  # listed only: shifted by an earlier run
                if seen == skip:
                    same = path == last
                    if not same:
                        break
                    continue
                batch.append(path)
                if len(batch) >= BATCH:
                    n += shift_batch(batch, base)
                    batch = []
                    if key["started"] and not DRY:
                        save_point(cursor, key, seen, path)
            entries.close()
            if same and seen >= skip:
                break
            skip, last = 0, None  # the layer is not the one the point was saved on: walk it whole
        batch.append(upper)  # last: its owner marks the layer done, so a cut-off run is redone next boot
        n += shift_batch(batch, base)
        if not DRY and os.path.exists(cursor):
            os.remove(cursor)
        print(f"{'would shift' if DRY else 'shifted'} {n} entries of {cid[:12]} back from {bu}", flush=True)


# DAH-7354: --bundle BUNDLE is what lium-sysbox-runc runs before Sysbox creates one container. Sysbox chowns a pod's
# writable layer into its uid range during create but records that chown for its stop-time revert only once the start
# succeeded, so a start that fails after it (a GPU not up yet at boot) leaves the layer in the range. Sysbox ID-shifts a
# container only when its rootfs top is owned by 0:0, so the next start would map nothing and sudo and apt break.
# Exits: 0 nothing to do, 10 shifted back, 20 the layer could not be told stale (left as is, the wrapper logs it),
# 1 a stale layer that could not be shifted back (the wrapper refuses that one create).
CLEAN, SHIFTED_BACK, UNRESOLVED = 0, 10, 20


def unescape(field):
    # /proc/self/mountinfo octal-escapes space, tab, newline and backslash
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), field)


def mount_upper(rootfs):
    """upperdir of the overlay mounted at rootfs (a host path), from the topmost mount there; None if it is not one."""
    upper = None
    with open(ROOT + "/proc/self/mountinfo") as f:
        for line in f:
            left, sep, right = line.rstrip("\n").partition(" - ")
            fields, tail = left.split(" "), right.split(" ")
            if not sep or len(fields) < 5 or len(tail) < 3 or unescape(fields[4]) != rootfs:
                continue
            # shortcut: a comma inside the path splits it, as in the boot reset's ctr read; no layer path has one
            opts = [o for o in tail[2].split(",") if o.startswith("upperdir=")] if tail[0] == "overlay" else []
            upper = unescape(opts[-1][len("upperdir="):]) if opts else None
    return upper


def resolve_upper(upper, rootfs):
    """An absolute upperdir as is; a relative one (options past a page: Docker's overlay2 driver gives <id>/diff from its
    home, containerd <n>/fs from its snapshots dir) only when exactly one of those places has it."""
    if upper.startswith("/"):
        return upper
    places = {os.path.dirname(os.path.dirname(rootfs))}
    for store in ("/var/lib/containerd", data_root()[len(ROOT):] + "/containerd/daemon"):
        places.add(store + "/io.containerd.snapshotter.v1.overlayfs/snapshots")
    found = [p + "/" + upper for p in sorted(places) if os.path.isdir(ROOT + p + "/" + upper)]
    return found[0] if len(found) == 1 else None


def bundle_mode(bundle):
    global JOURNAL
    # until the layer is shown stale nothing is touched, so any read failure leaves it as it is
    try:
        spec = json.load(open(ROOT + bundle + "/config.json"))
        rootfs = os.path.join(bundle, spec["root"]["path"])  # an absolute root.path stays as it is
        upper = mount_upper(rootfs)
        if upper is None:
            print(f"unresolved: no overlay mounted at ...{rootfs[-100:]}", flush=True)
            return UNRESOLVED
        resolved = resolve_upper(upper, rootfs)
        if resolved is None:
            print(f"unresolved: relative upperdir ...{upper[-100:]} not found once", flush=True)
            return UNRESOLVED
        uids, gids = subid("/etc/subuid"), subid("/etc/subgid")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        print(f"unresolved: {type(e).__name__}: {e}"[:200], flush=True)
        return UNRESOLVED
    # its own journal: other containers may be created at the same time. Replayed before anything is decided: a shift
    # cut off after its last chown leaves the top unshifted (clean) with setuid bits or capabilities still stripped.
    # A replay that fails raises, so the wrapper refuses this create rather than start the damaged layer.
    JOURNAL = ROOT + "/var/lib/lium-sysbox-layer-reset/pending-" + hashlib.sha256(resolved.encode()).hexdigest()[:16] + ".jsonl"
    if not DRY:
        replay_journal()
    try:
        top = os.lstat(ROOT + resolved)
    except OSError as e:
        print(f"unresolved: {type(e).__name__}: {e}"[:200], flush=True)
        return UNRESOLVED
    if not uids or not gids:
        return CLEAN  # no sysbox range: no layer can be in one
    bu, bg = pod_base(top.st_uid, uids), pod_base(top.st_gid, gids)
    if bu is None and bg is None:
        return CLEAN  # owned outside sysbox's range: 0:0 after Sysbox's own revert, or a layer Sysbox never chowned
    # Sysbox gives a pod the same slice of its uid and gid ranges. A top in one slice of both is this container's own
    # earlier chown (no other container's chown reaches this layer); anything else is not proven, so it is not touched
    if bu is None or bg is None or bu - uids[0] != bg - gids[0]:
        print(f"unresolved: top owned {top.st_uid}:{top.st_gid}, not one slice of sysbox's range", flush=True)
        return UNRESOLVED
    n = shift_layer(ROOT + resolved, ((bu, uids[1]), (bg, gids[1])))
    print(f"{'would shift' if DRY else 'shifted'} {n} entries of ...{resolved[-80:]} back from {bu}", flush=True)
    return SHIFTED_BACK


def layer_mode(upper):
    # DAH-8672: --layer DIR is one stopped, unmounted layer while Docker runs; the validator runs it before it gives the
    # layer to another container. Every entry is looked at: Sysbox changes the top first, so a clean top proves nothing.
    global JOURNAL
    if os.path.exists(JOURNAL):
        print("refused: the whole-host repair is unfinished")
        return 1
    JOURNAL = ROOT + "/var/lib/lium-sysbox-layer-reset/pending-" + hashlib.sha256(upper.encode()).hexdigest()[:16] + ".jsonl"
    replay_journal()  # finishes a repair that was cut off at this path
    uids, gids = subid("/etc/subuid"), subid("/etc/subgid")
    if not uids or not gids:
        return CLEAN  # no sysbox range: no layer can be in one
    slices = set()
    for path in itertools.chain([ROOT + upper], walk(ROOT + upper)):
        with reach(path) as p:
            owner = os.lstat(p)
        for base, first in ((pod_base(owner.st_uid, uids), uids[0]), (pod_base(owner.st_gid, gids), gids[0])):
            if base is not None:
                slices.add(base - first)
    if not slices:
        return CLEAN
    if len(slices) > 1:
        print(f"refused: owners from several slices {sorted(slices)}")
        return 1
    offset = slices.pop()
    shift_layer(ROOT + upper, ((uids[0] + offset, uids[1]), (gids[0] + offset, gids[1])))
    return SHIFTED_BACK


if "--layer" in sys.argv:
    sys.exit(layer_mode(sys.argv[sys.argv.index("--layer") + 1]))
if "--bundle" in sys.argv:
    try:
        sys.exit(bundle_mode(sys.argv[sys.argv.index("--bundle") + 1]))
    except IndexError:
        print("unresolved: --bundle needs a directory", flush=True)
        sys.exit(UNRESOLVED)
    except Exception as e:  # noqa: BLE001 - shown stale, then the shift failed: the wrapper refuses this create
        print(f"failed: {type(e).__name__}: {e}"[:300], flush=True)
        sys.exit(1)
main()
PY
}

shift_sysbox_layers_back_at_boot() {
    # Sysbox chowns a pod's writable layer into its uid range on start and back on a stop it sees. After an unclean
    # stop (power loss, hard reset) the layer stays shifted, and the restart-policy start at boot mounts the image
    # layers unmapped: every image file is host uid 0, nobody inside the pod, so sudo and apt break (DAH-6503;
    # reproduced: a hard reset always, a clean reboot never). A boot oneshot before Docker shifts such a layer back.
    local bin unit dropin address mounts seen root="" no_link=""
    address=$(docker_containerd_address)
    # Docker's effective data-root (its --data-root flag or --config-file included), as check_total_disk_for_vram reads it
    if [ -z "${SYSBOX_SETUP_HOST_ROOT:-}" ]; then
        root=$(docker info --format '{{.DockerRootDir}}' 2>/dev/null)
        [ -n "$root" ] || layer_reset_step docker-root || return 1
    fi
    # the disk the reset reads: Docker's own unit waits for a nofail data-disk mount, local-fs.target does not
    mounts=$root
    [ -n "$mounts" ] || mounts=$(python3 -Ic 'import json, sys; print(json.load(open(sys.argv[1])).get("data-root") or "")' \
        "$(host_path /etc/docker/daemon.json)" 2>/dev/null)
    # DAH-8784: Sysbox 0.7.2 takes a container for removed once /var/lib/docker/containers/<id> is missing, a fixed path.
    # With Docker's data elsewhere, a quick restart then deleted what Sysbox keeps for the pod (its Docker, k3s, BuildKit)
    seen=$(host_path /var/lib/docker/containers)
    if [ -n "$mounts" ] && [ "${mounts%/}" != /var/lib/docker ] && ! [ "$seen" -ef "$mounts/containers" ]; then
        # rmdir takes an empty folder from an earlier data-root; a filled one is the provider's and stays
        { [ -L "$seen" ] || [ ! -e "$seen" ] || rmdir "$seen"; } && mkdir -p "$(dirname "$seen")" \
            && ln -sfn "$mounts/containers" "$seen" \
            || no_link="$seen cannot become a link to Docker's containers: move it away, then run this step again"
    fi
    bin=$(host_path /usr/local/sbin/lium-sysbox-layer-reset)
    unit=$(host_path /etc/systemd/system/lium-sysbox-layer-reset.service)
    dropin=$(host_path /etc/systemd/system/docker.service.d/lium-sysbox-layer-reset.conf)
    # only the link is missing: the validator asks each cycle, and a daemon-reload can cut the GPUs off running pods. A
    # moved data-root is written once more: the boot reset would look for the pods in the old one
    if [ -n "$no_link" ] && grep -qx "# lium-layer-reset-no-link-version=$LAYER_RESET_VERSION" "$unit" 2>/dev/null \
        && grep -qxF "$(systemd_env LIUM_DOCKER_DATA_ROOT "$root")" "$unit"; then
        echo "$no_link" >&2
        layer_reset_step containers-link || return 1
    fi
    mkdir -p "$(dirname "$bin")" "$(dirname "$unit")" "$(dirname "$dropin")" || layer_reset_step mkdir || return 1
    layer_reset_program > "$bin" || layer_reset_step program || return 1
    chmod 755 "$bin" || layer_reset_step program || return 1
    # the version line goes in last, once the unit is enabled and Docker's drop-in is in place: a cut-off or failed
    # install reads as an old version (no line), so the validator installs again next check
    cat > "$unit" <<UNIT || layer_reset_step unit || return 1
[Unit]
Description=Lium: shift sysbox pods' layers back after an unclean stop
After=local-fs.target sysbox.service sysbox-mgr.service containerd.service
Before=docker.service
RequiresMountsFor=$(systemd_quote "${mounts:-/var/lib/docker}")

[Service]
Type=oneshot
# active for the rest of the boot: a later Docker restart (live-restore keeps pods running) never reruns it
RemainAfterExit=yes
# the walk holds one open directory per level of a layer (PATH_MAX allows ~2048)
LimitNOFILE=65536
# a oneshot has no start timeout by default: a reset that hangs must not hold Docker's start for the whole boot. A
# reset cut off here gets its journal replayed on the next boot, and is redone there
TimeoutStartSec=15min
$(systemd_env LIUM_CONTAINERD_ADDRESS "$address")
$(systemd_env LIUM_DOCKER_DATA_ROOT "$root")
ExecStart=/usr/bin/python3 -I /usr/local/sbin/lium-sysbox-layer-reset

[Install]
WantedBy=multi-user.target
UNIT
    if [ -z "${SYSBOX_SETUP_HOST_ROOT:-}" ]; then
        systemctl is-active -q docker && touch /run/lium-docker-started  # this boot's Docker already started
        # Docker must never depend on a unit that is not enabled: no drop-in until enable succeeded, none left after
        # a failure (an older install's drop-in included)
        if ! systemctl daemon-reload; then
            layer_reset_step daemon-reload
        elif ! systemctl enable lium-sysbox-layer-reset.service >/dev/null; then
            layer_reset_step enable
        fi || { rm -f "$dropin"; systemctl daemon-reload >/dev/null 2>&1; return 1; }
    fi
    # DAH-7052: Docker starts after the reset (After=), whether it worked or not (Wants=, not Requires=): a reset that
    # fails or times out costs the pods it did not shift their sudo/apt until the next boot, never Docker and the
    # executor on the whole host (the reset log names the failure)
    if ! printf '[Unit]\nWants=lium-sysbox-layer-reset.service\nAfter=lium-sysbox-layer-reset.service\n[Service]\nExecStartPost=/bin/touch /run/lium-docker-started\n' \
        > "$dropin"; then
        layer_reset_step drop-in
    elif ! sed -i "1i # lium-layer-reset-${no_link:+no-link-}version=$LAYER_RESET_VERSION" "$unit"; then
        layer_reset_step version-line
    fi || { rm -f "$dropin"; [ -n "${SYSBOX_SETUP_HOST_ROOT:-}" ] || systemctl daemon-reload >/dev/null 2>&1; return 1; }
    [ -n "${SYSBOX_SETUP_HOST_ROOT:-}" ] || systemctl daemon-reload || layer_reset_step daemon-reload || return 1
    # the reset is in place, but with no version line: the validator runs this step again until the link is made
    [ -z "$no_link" ] || { echo "$no_link" >&2; layer_reset_step containers-link; }
}

sysbox_runtime_path() {
    # set_path ("" = read only) CFG REAL_FILE: prints the sysbox-runc runtime path daemon.json had; with a path, points the
    # runtime at it (written whole, then renamed, mode kept), keeping the earlier path in REAL_FILE unless it was the wrapper
    python3 -I - "$@" <<'PY'
import json, os, shutil, sys
new, cfg, real_file, wrapper = sys.argv[1:5]
d = json.load(open(cfg))
rt = (d.get("runtimes") or {}).get("sysbox-runc") if isinstance(d, dict) else None
if not isinstance(rt, dict) or not isinstance(rt.get("path"), str) or not rt["path"]:
    sys.exit(f"no sysbox-runc runtime path in {cfg}")
print(rt["path"])
if not new or rt["path"] == new:
    sys.exit(0)
if rt["path"] != wrapper:
    # dockerd looks a bare name up in its PATH; the wrapper execs an absolute path
    real = rt["path"] if rt["path"].startswith("/") else shutil.which(rt["path"]) or "/usr/bin/sysbox-runc"
    with open(real_file + ".new", "w") as f:
        f.write(real + "\n")
    os.replace(real_file + ".new", real_file)
rt["path"] = new
tmp = cfg + ".lium-new"
with open(tmp, "w") as f:
    json.dump(d, f, indent=4)
    f.write("\n")
os.chmod(tmp, os.stat(cfg).st_mode & 0o7777)
os.replace(tmp, cfg)
PY
}

docker_reload_runtime() {
    # Docker re-reads its runtimes on a reload (SIGHUP): running containers and their shims are not touched. A reload
    # dockerd rejects still exits 0, so the runtime Docker reports is read back
    [ -n "${SYSBOX_SETUP_HOST_ROOT:-}" ] && return 0
    systemctl is-active -q docker || return 0
    # Docker 29.0 to 29.2 loses its configured DNS servers on a reload, so containers started later resolve nothing
    # (moby#52060). There the new path waits for Docker's next start.
    docker_version_ge 29 0 && ! docker_version_ge 29 3 && return 0
    systemctl reload docker || return 1
    # the reload only signals dockerd, which applies it a moment later: until then `docker info` shows the old path
    local i
    for i in $(seq 20); do
        docker info --format '{{json .Runtimes}}' 2>/dev/null | python3 -Ic \
            'import json, sys; sys.exit(json.load(sys.stdin).get("sysbox-runc", {}).get("path") != sys.argv[1])' "$1" \
            && return 0
        sleep 0.5
    done
    return 1
}

install_sysbox_runtime_wrapper() {
    # DAH-7354: Docker's sysbox-runc runtime becomes lium-sysbox-runc. Before each create it runs the reset's --bundle
    # mode on that container's writable layer, then execs sysbox-runc with the same arguments. A Sysbox start that failed
    # after chowning the layer (a GPU not up yet at boot) left it in the pod's range, and Sysbox maps nothing for a
    # rootfs whose top is not owned by 0:0, so the pod would start with sudo and apt broken. Running pods are untouched.
    local wrapper exec="" cfg real_file was
    wrapper=/usr/local/sbin/lium-sysbox-runc
    real_file=$(host_path /etc/lium/sysbox-runc.real)
    # the reset program the wrapper runs; it is in place also when only the containers link is missing
    shift_sysbox_layers_back_at_boot || [ "$LAYER_RESET_FAILED_STEP" = containers-link ] || return 1
    [ -z "${SYSBOX_SETUP_HOST_ROOT:-}" ] && exec=$(systemctl show -p ExecStart --value docker 2>/dev/null)
    # dockerd refuses to start when one runtime name is set both by flag and in daemon.json
    if grep -q -- '--add-runtime[= ]sysbox-runc=' <<<"$exec"; then layer_reset_step runtime-flag; return 1; fi
    cfg=$(grep -o -- '--config-file[= ][^ ;]*' <<<"$exec" | head -1); cfg=${cfg#--config-file}; cfg=${cfg#[= ]}
    cfg=${cfg:-/etc/docker/daemon.json}
    mkdir -p "$(host_path /etc/lium)" "$(host_path /var/log/lium)" "$(dirname "$(host_path $wrapper)")" \
        || layer_reset_step mkdir || return 1
    cat > "$(host_path $wrapper).new" <<'PY' || layer_reset_step wrapper || return 1
#!/usr/bin/python3 -I
# Lium (nvidia_docker_sysbox_setup.sh --install-runtime-wrapper, DAH-7354): Docker's sysbox-runc runtime. On create and
# run it first shifts back a writable layer a failed Sysbox start left in the pod's uid range (lium-sysbox-layer-reset
# --bundle), then execs sysbox-runc with the same arguments. It refuses only a create whose layer it proved stale and
# could not shift back; every other outcome runs sysbox-runc. All but a clean layer are logged for the validator.
import json, os, subprocess, sys, time

ROOT = os.environ.get("LIUM_LAYER_RESET_ROOT", "")
REAL = "/etc/lium/sysbox-runc.real"
RESET = "/usr/local/sbin/lium-sysbox-layer-reset"
LOG = "/var/log/lium/sysbox-runc.jsonl"
LOG_MAX = 1 << 20  # the validator moves it away at each check; this bounds a host it no longer checks
VALUE_FLAGS = {"--root", "--log", "--log-format", "--criu", "--rootless"}  # runc's global flags that take a value


def real_runtime():
    try:
        path = open(ROOT + REAL).read().strip()
    except OSError:
        path = ""
    if not path.startswith("/") or os.path.realpath(ROOT + path) == os.path.realpath(__file__):
        path = "/usr/bin/sysbox-runc"
    return path


def log(event, cid, detail):
    entry = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "event": event, "container": cid[:64],
             "detail": detail[-300:]}
    try:
        if os.path.getsize(ROOT + LOG) > LOG_MAX:
            os.replace(ROOT + LOG, ROOT + LOG + ".old")
    except OSError:
        pass
    try:
        with open(ROOT + LOG, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        pass  # a log that cannot be written never stops a create


def subcommand(args):
    i = 0
    while i < len(args):
        if args[i] in VALUE_FLAGS:
            i += 2
        elif args[i].startswith("-"):
            i += 1
        else:
            return i
    return None


def bundle_of(args, i):
    for j in range(i + 1, len(args)):
        if args[j] in ("--bundle", "-b") and j + 1 < len(args):
            return args[j + 1]
        if args[j].startswith("--bundle="):
            return args[j].split("=", 1)[1]
    return os.getcwd()  # runc's default bundle


def heal(args):
    """False only for a layer shown stale and not shifted back."""
    i = subcommand(args)
    if i is None or args[i] not in ("create", "run"):
        return True
    cid = args[-1]
    try:
        if not os.path.exists(ROOT + RESET):
            log("unresolved", cid, "reset program missing")
            return True
        r = subprocess.run([sys.executable, "-I", ROOT + RESET, "--bundle", bundle_of(args, i)],
                           capture_output=True, text=True)
        out = (r.stdout + r.stderr).strip()
    except Exception as e:  # noqa: BLE001 - nothing shown stale yet: sysbox-runc runs
        log("unresolved", cid, f"{type(e).__name__}: {e}")
        return True
    if r.returncode == 10:
        log("shifted_back", cid, out)
    elif r.returncode == 1:
        log("create_refused", cid, out)
        print(f"lium-sysbox-runc: refused to create {cid[:12]}: a failed earlier start left its writable layer in a "
              f"pod uid range and it could not be shifted back ({out[-200:]})", file=sys.stderr)
        return False
    elif r.returncode != 0:
        log("unresolved", cid, f"exit {r.returncode}: {out}")
    return True


args = sys.argv[1:]
if not heal(args):
    sys.exit(1)
real = real_runtime()
os.execv(ROOT + real, [real] + args)
PY
    sed -i "2i # lium-sysbox-runc-version=$SYSBOX_RUNTIME_WRAPPER_VERSION" "$(host_path $wrapper).new" \
        && chmod 755 "$(host_path $wrapper).new" && mv -f "$(host_path $wrapper).new" "$(host_path $wrapper)" \
        || layer_reset_step wrapper || return 1
    was=$(sysbox_runtime_path "$wrapper" "$(host_path "$cfg")" "$real_file" "$wrapper" 2>&1) \
        || { layer_reset_step daemon-json; echo "$was" >&2; return 1; }
    echo "$cfg" > "$(host_path /etc/lium/sysbox-runc.daemon-json)" || layer_reset_step daemon-json || return 1
    if ! docker_reload_runtime "$wrapper"; then
        # Docker did not take it: put the runtime back the way it was, so creates never depend on a half install
        sysbox_runtime_path "$(cat "$real_file")" "$(host_path "$cfg")" "$real_file" "$wrapper" >/dev/null 2>&1
        docker_reload_runtime "$(cat "$real_file")"
        layer_reset_step reload
        return 1
    fi
}

remove_sysbox_runtime_wrapper() {
    # the way back: the runtime path it had before the install and a Docker reload. The wrapper's files stay: every
    # container created through it has a shim that keeps calling that path (kill, delete, exec) for the container's life,
    # and the wrapper only passes those through to sysbox-runc.
    local wrapper=/usr/local/sbin/lium-sysbox-runc cfg real_file real
    real_file=$(host_path /etc/lium/sysbox-runc.real)
    cfg=$(cat "$(host_path /etc/lium/sysbox-runc.daemon-json)" 2>/dev/null); cfg=${cfg:-/etc/docker/daemon.json}
    real=$(cat "$real_file" 2>/dev/null); real=${real:-/usr/bin/sysbox-runc}
    if [ "$(sysbox_runtime_path "" "$(host_path "$cfg")" "$real_file" "$wrapper" 2>/dev/null)" = "$wrapper" ]; then
        sysbox_runtime_path "$real" "$(host_path "$cfg")" "$real_file" "$wrapper" >/dev/null || return 1
        if ! docker_reload_runtime "$real"; then
            # Docker may still run the wrapper: the file says so again, so the validator and a retry see it installed
            sysbox_runtime_path "$wrapper" "$(host_path "$cfg")" "$real_file" "$wrapper" >/dev/null 2>&1
            docker_reload_runtime "$wrapper" >/dev/null 2>&1
            return 1
        fi
    fi
}

remove_layer_reset() {
    # DAH-7052: the way back from shift_sysbox_layers_back_at_boot. Docker's drop-in goes first (it is what ties
    # Docker's start to the reset), then the unit is disabled and its files removed, so the scrape reads it as not
    # installed and the validator stops; a daemon-reload, never a Docker stop or restart, so running pods are untouched
    local unit
    unit=$(host_path /etc/systemd/system/lium-sysbox-layer-reset.service)
    rm -f "$(host_path /etc/systemd/system/docker.service.d/lium-sysbox-layer-reset.conf)" || return 1
    if [ -z "${SYSBOX_SETUP_HOST_ROOT:-}" ] && [ -e "$unit" ]; then
        systemctl disable lium-sysbox-layer-reset.service >/dev/null 2>&1 || return 1
    fi
    if [ -e "$(host_path /var/lib/lium-sysbox-layer-reset/pending.jsonl)" ]; then
        # a cut-off reset left setuid bits and capabilities only the program restores: it stays, and so does the unit
        # file (disabled, it never runs; the scrape keeps reporting it, so the validator retries) until a --replay-only.
        # The program is rewritten from this script: an older one (version 2 or 3) has no --replay-only
        local bin
        bin=$(host_path /usr/local/sbin/lium-sysbox-layer-reset)
        layer_reset_program > "$bin" && chmod 755 "$bin" || return 1
        [ -n "${SYSBOX_SETUP_HOST_ROOT:-}" ] || systemctl daemon-reload
        return 3
    fi
    rm -f "$unit" || return 1
    # DAH-7354: lium-sysbox-runc runs the program before every create, and its file outlives its install (see
    # remove_sysbox_runtime_wrapper); without the program a stale layer would start with sudo and apt broken
    [ -e "$(host_path /usr/local/sbin/lium-sysbox-runc)" ] || rm -f "$(host_path /usr/local/sbin/lium-sysbox-layer-reset)" \
        || return 1
    [ -n "${SYSBOX_SETUP_HOST_ROOT:-}" ] || systemctl daemon-reload
}

create_nvidia_device_nodes_before_docker() {
    # A pod is created with every GPU device node it uses as an explicit --device (they keep the GPUs readable across a
    # systemd daemon-reload). The driver makes those nodes only when something first opens a GPU, so at boot Docker's
    # restart-policy start can come before them and fails "error gathering device information while adding custom
    # device /dev/nvidiaN": the pod stays down until it is recreated. A boot oneshot before Docker makes them first.
    local bin unit dropin
    bin=$(host_path /usr/local/sbin/lium-nvidia-device-nodes)
    unit=$(host_path /etc/systemd/system/lium-nvidia-device-nodes.service)
    dropin=$(host_path /etc/systemd/system/docker.service.d/lium-nvidia-device-nodes.conf)
    mkdir -p "$(dirname "$bin")" "$(dirname "$unit")" "$(dirname "$dropin")" || return 1
    cat > "$bin" <<'SH' || return 1
#!/bin/sh
# Lium (nvidia_docker_sysbox_setup.sh): create the NVIDIA device nodes at boot, before Docker starts the pods that
# use them. nvidia-modprobe only loads the modules and makes the nodes; it does not touch the GPUs.
gpus="${LIUM_NVIDIA_GPUS_DIR:-/proc/driver/nvidia/gpus}"
minors() {
    for info in "$gpus"/*/information; do
        [ -r "$info" ] && sed -n 's/^Device Minor:[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$info"
    done; }
if command -v nvidia-modprobe >/dev/null 2>&1; then
    nvidia-modprobe -c=255  # loads nvidia, makes /dev/nvidiactl
    for minor in $(minors); do nvidia-modprobe -c="$minor"; done  # /dev/nvidia<minor>
    nvidia-modprobe -u -c=0  # /dev/nvidia-uvm and /dev/nvidia-uvm-tools
    nvidia-modprobe -m  # /dev/nvidia-modeset
    exit 0
fi
# No nvidia-modprobe (Ubuntu's nvidia-utils-*-server do not ship it): load the modules and make the nodes from their
# numbers, as nvidia-modprobe does. 195 is the driver's fixed major; 255 nvidiactl, 254 modeset; mode 0666 its default.
dev="${LIUM_NVIDIA_DEV_DIR:-/dev}"
mk() { [ -e "$dev/$1" ] || mknod -m 666 "$dev/$1" c "$2" "$3"; }
modprobe nvidia || exit 0
mk nvidiactl 195 255
for minor in $(minors); do mk "nvidia$minor" 195 "$minor"; done
if modprobe nvidia-uvm; then
    uvm=$(awk '$2 == "nvidia-uvm" {print $1}' "${LIUM_NVIDIA_PROC_DEVICES:-/proc/devices}")
    [ -n "$uvm" ] && mk nvidia-uvm "$uvm" 0 && mk nvidia-uvm-tools "$uvm" 1
fi
modprobe nvidia-modeset && mk nvidia-modeset 195 254
exit 0
SH
    chmod 755 "$bin" || return 1
    cat > "$unit" <<'UNIT' || return 1
[Unit]
Description=Lium: create the NVIDIA device nodes before Docker starts the pods
After=systemd-modules-load.service
Before=docker.service

[Service]
Type=oneshot
RemainAfterExit=yes
# a hung nvidia-modprobe is killed here, so Docker (which only Wants this unit) still starts:
# SIGKILL at the start timeout (systemd 246+), and a short stop wait bounds it on older systemd
TimeoutStartSec=60
TimeoutStartFailureMode=kill
TimeoutStopSec=5
ExecStart=/usr/local/sbin/lium-nvidia-device-nodes

[Install]
WantedBy=multi-user.target
UNIT
    # Wants, not Requires: a node it could not make fails only the pod that needs it, never Docker itself
    printf '[Unit]\nWants=lium-nvidia-device-nodes.service\nAfter=lium-nvidia-device-nodes.service\n' > "$dropin" || return 1
    [ -n "${SYSBOX_SETUP_HOST_ROOT:-}" ] && return 0
    systemctl daemon-reload && systemctl enable lium-nvidia-device-nodes.service >/dev/null 2>&1
}

self_cmd() {
    # how to run this script again: the file when there is one, else the one-liner (curl | bash). A leading VAR=VALUE
    # argument goes after sudo (sudo's env_reset drops variables set before it); the rest are the script's options.
    local env=""
    case "${1:-}" in *=*) env="$1 "; shift ;; esac
    if [ -f "$0" ]; then
        echo "sudo ${env}bash $0${1:+ $*}"
    else
        echo "curl -fsSL https://raw.githubusercontent.com/Datura-ai/lium-io/main/neurons/executor/nvidia_docker_sysbox_setup.sh | sudo ${env}bash${1:+ -s -- $*}"
    fi
}

os_release_field() {
    # VERSION_ID / ID from /etc/os-release, empty when the file or the key is missing
    local file
    file=$(host_path /etc/os-release)
    [ -r "$file" ] && sed -n "s/^$1=\"\{0,1\}\([^\"]*\)\"\{0,1\}$/\1/p" "$file" | head -1
}

daemon_feature_off() {
    # true when /etc/docker/daemon.json sets features.<$1> to false (jq when present; jq itself
    # is one of the packages this script installs, so fall back to grep before it exists)
    local file
    file=$(host_path /etc/docker/daemon.json)
    [ -r "$file" ] || return 1
    if command -v jq &>/dev/null; then
        [ "$(jq -r --arg k "$1" '.features[$k]' "$file" 2>/dev/null)" = "false" ]
    else
        grep -Eq "\"$1\"[[:space:]]*:[[:space:]]*false" "$file"
    fi
}

routes_over() {
    # the routes of any table that cover $1 or a part of it, without default ones and a full-tunnel VPN's two halves
    local routes
    routes=$(ip -o -4 route show table all match "$1" && ip -o -4 route show table all root "$1") \
        || { echo "routes not read"; return; }
    grep -Ev '^([a-z]+ )?default |^(0|128)\.0\.0\.0/1 ' <<< "$routes" || true
}

# The sysbox .deb's config script exits 1 when dockerd runs, daemon.json lacks bip / default-address-pools
# (matched line by line, so the file must be indented) and any container exists, before its postinst runs.
# Write them first, so the provider's containers stay (Docker is restarted in step 5): the .deb's own subnets
# ($1 bip, $2 pool base), or a free one where the host already has that network. Docker gives its networks
# 172.18, 172.19, 172.20 … in turn, so a few compose projects are enough to take the .deb's.
free_docker_subnet() {
    # $1, or the same address in the highest free 172.x /16. $2: CIDRs whose /16 is taken, one per line
    local subnet
    for subnet in "$1" $(seq -f "172.%g.${1#*.*.}" 31 -1 16); do
        ! grep -q "^${subnet%.*.*}\." <<< "$2" || continue
        if [ -z "$(routes_over "${subnet%.*.*}.0.0/16")" ]; then
            echo "$subnet"
            return 0
        fi
    done
    return 1
}

seed_sysbox_network_config() {
    local file bip pool
    file=$(host_path /etc/docker/daemon.json)
    docker ps -a --format '{{.ID}}' 2>/dev/null | grep -q . || return 0
    [ -n "$1" ] && [ -n "$2" ] || { fail "Could not read sysbox's Docker subnets from its package."; return 1; }
    mkdir -p "$(dirname "$file")"
    [ -s "$file" ] || echo '{}' > "$file"
    bip=$(jq -r '.bip // empty' "$file")
    pool=$(jq -r '."default-address-pools"[]?.base' "$file")
    if { [ -z "$bip" ] && ! bip=$(free_docker_subnet "$1" "${pool:-$2}"); } ||
       { [ -z "$pool" ] && ! pool=$(free_docker_subnet "$2" "$bip"); }; then
        fail "No free subnet for Docker ($(for n in {31..16}; do grep -q "^172\.$n\." <<< "$bip"$'\n'"$pool" || routes_over "172.$n.0.0/16"; done | head -1)): set \"bip\" and \"default-address-pools\" in /etc/docker/daemon.json yourself, then re-run."
        return 1
    fi
    jq --indent 4 --arg bip "${bip:-}" --arg pool "${pool:-}" 'if (.bip // "") == "" then .bip = $bip else . end
        | if ((."default-address-pools" // []) | length) == 0 then ."default-address-pools" = [{"base": $pool, "size": 24}] else . end' \
        "$file" > "$file.tmp" && mv "$file.tmp" "$file" || { fail "Failed to update $file (invalid JSON?)."; return 1; }
    ok "Docker network settings for sysbox are in daemon.json (applied at the Docker restart below)."
}

check_root() {
    [ "$(id -u)" -eq 0 ] && { pf_pass "Running as root."; return 0; }
    pf_fix "Not running as root — the checks read Docker's socket and the kernel modules." \
        "$(self_cmd "${CHECK_MODE_OPTION:-}")"
}

check_arch() {
    local arch
    arch=$(uname -m)
    case "$arch" in x86_64|aarch64|arm64) pf_pass "Architecture $arch."; return 0 ;; esac
    pf_fix "Architecture $arch — sysbox ships for x86_64 and aarch64 only." "Use an x86_64 or aarch64 host."
}

hwe_2204_packages() {
    # $1 the running kernel. A host on NVIDIA's own kernel (DGX OS 6) stays on that line, and a driver that came as
    # prebuilt modules needs them for the new kernel too, or the GPUs are gone after the reboot.
    local flavour=generic modules
    case "$1" in *-nvidia*) flavour=nvidia ;; esac
    modules=$(dpkg-query -W -f '${db:Status-Abbrev}${Package}\n' 'linux-modules-nvidia-*' 2>/dev/null \
        | sed -nE "s/^ii *(linux-modules-nvidia-[0-9]+(-server)?(-open)?)-$flavour\$/\\1/p" | tail -1)
    echo "linux-$flavour-hwe-22.04${modules:+ $modules-$flavour-hwe-22.04}"
}

check_kernel() {
    local kernel version_id reboot=" && sudo reboot"
    kernel=$(uname -r)
    if kernel_supports_idmapped; then
        pf_pass "Kernel $kernel (>= 5.19, ID-mapped mounts available)."
        return 0
    fi
    if [ "${SYSBOX_SKIP_KERNEL_CHECK:-0}" = "1" ]; then
        pf_pass "Kernel $kernel accepted because SYSBOX_SKIP_KERNEL_CHECK=1 is set."
        return 0
    fi
    # a new kernel and a new driver share one reboot: the driver's FIX line, printed later, has it
    (check_nvidia_driver) &>/dev/null || reboot="   # no reboot yet: the NVIDIA driver FIX below ends with it"
    version_id=$(os_release_field VERSION_ID)
    case "$version_id" in
        22.04) pf_fix "Kernel $kernel is below 5.19 — sysbox cannot pass GPUs through without ID-mapped mounts." \
                   "sudo apt-get install -y $(hwe_2204_packages "$kernel")$reboot" \
                   "Before rebooting: stop any rentals; 'dkms status' must list the nvidia module, or the command above a linux-modules-nvidia package, or the driver will not load on the new kernel." \
                   "If this kernel is known to carry the ID-mapped mounts backport: $(self_cmd SYSBOX_SKIP_KERNEL_CHECK=1)" ;;
        20.04) pf_fix "Kernel $kernel is below 5.19 and Ubuntu 20.04 tops out at 5.15 even with HWE." \
                   "Upgrade the host to Ubuntu 22.04 or newer (sudo do-release-upgrade), then re-run this script." ;;
        *)     pf_fix "Kernel $kernel is below 5.19 — sysbox cannot pass GPUs through without ID-mapped mounts." \
                   "Install a 5.19+ kernel for your distribution and reboot, then re-run this script." ;;
    esac
}

check_docker() {
    local version
    if ! command -v docker &>/dev/null; then
        pf_fix "Docker is not installed." "curl -fsSL https://get.docker.com | sudo sh"
        return 1
    fi
    if ! docker ps &>/dev/null; then
        pf_fix "Docker daemon is not running (docker ps failed)." "sudo systemctl enable --now docker"
        return 1
    fi
    version=$(docker_server_version)
    if [ -z "$version" ]; then
        pf_fix "Docker is running but reported no server version." "docker version   # then sudo systemctl restart docker"
        return 1
    fi
    # 29.1 with sysbox 0.7.1 took a fresh host end to end to listed on 7 Oct 2026
    if docker_version_ge 29 0 && ! docker_version_ge 29 1; then
        pf_pass "Docker $version (29.0 is untested with sysbox; 28.x and 29.1+ are)."
    else
        pf_pass "Docker $version."
    fi
}

check_docker_features() {
    # Docker 29.2 routes --gpus through CDI and 29.5 gives containers a time namespace; sysbox
    # accepts neither. The install step writes both keys; this reports whether they are set.
    local version missing=""
    version=$(docker_server_version)
    [ -n "$version" ] || { pf_skip "Docker 29 settings — Docker is not running."; return 0; }
    if ! docker_version_ge 29 2; then
        pf_pass "Docker $version needs no daemon.json features (cdi / time-namespaces appear in 29.2 / 29.5)."
        return 0
    fi
    daemon_feature_off cdi || missing="cdi"
    if docker_version_ge 29 5 && ! daemon_feature_off time-namespaces; then
        missing="${missing:+$missing, }time-namespaces"
    fi
    if [ -z "$missing" ]; then
        pf_pass "Docker $version has the sysbox settings in /etc/docker/daemon.json (features.cdi$(docker_version_ge 29 5 && echo ' and features.time-namespaces') = false)."
        return 0
    fi
    local daemon_features_block='{"features":{"cdi":false}}'
    docker_version_ge 29 5 && daemon_features_block='{"features":{"cdi":false,"time-namespaces":false}}'
    pf_fix "Docker $version without features.$missing = false in /etc/docker/daemon.json — sysbox rejects its containers." \
        "$(self_cmd)   # writes the features block and restarts Docker; stop rentals first" \
        "or by hand: add $daemon_features_block to /etc/docker/daemon.json && sudo systemctl restart docker"
}

check_fuse3() {
    # sysbox-fs 0.7 mounts its FUSE file systems with fusermount3 (package fuse3), but the sysbox-ce .deb
    # depends only on fuse (v2): without fuse3 its postinst fails with "failed to pre-register with sysbox-fs"
    if command -v fusermount3 &>/dev/null; then
        pf_pass "fusermount3 (fuse3), which sysbox-fs $SYSBOX_VERSION needs."
        return 0
    fi
    pf_fix "fusermount3 is missing — sysbox-fs $SYSBOX_VERSION needs fuse3 and the sysbox-ce package does not install it." \
        "$(self_cmd)   # installs fuse3 before sysbox" \
        "or by hand: sudo apt-get install -y fuse3"
}

# Ubuntu 26.04 confines fusermount3 with an AppArmor profile that allows FUSE mounts only under $HOME,
# /mnt, /media, /tmp and /run/user: sysbox-fs mounts under /var/lib/sysboxfs and every sysbox container
# fails with "failed to pre-register with sysbox-fs" (fusermount3: mount failed: Permission denied)
FUSERMOUNT3_PROFILE=/etc/apparmor.d/fusermount3
FUSERMOUNT3_LOCAL=/etc/apparmor.d/local/fusermount3
FUSERMOUNT3_RULE='mount fstype=@{fuse_types} -> /var/lib/sysboxfs/**,'
# without it a stopped container's sysbox-fs mount stays behind and the next sysbox container start fails
FUSERMOUNT3_UMOUNT_RULE='umount /var/lib/sysboxfs/**,'

# only a profile the kernel holds in enforce mode binds. A file on disk is not enough: with apparmor=0 there is nothing to
# fix (apparmor_parser fails), and a profile the provider unloaded (aa-disable) must not be loaded back by a reload
fusermount3_profile_enforced() {
    [ -f "$(host_path "$FUSERMOUNT3_PROFILE")" ] \
        && grep -qxF 'fusermount3 (enforce)' "$(host_path /sys/kernel/security/apparmor/profiles)" 2>/dev/null
}

# the rules missing from the local profile, one per line (both are needed: a host with only the mount rule, e.g. added
# by hand, cannot unmount sysbox-fs)
# the local profile's active rules, one per line: AppArmor ignores everything after a '#'
fusermount3_local_rules() {
    sed -e 's/#.*//' -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' "$(host_path "$FUSERMOUNT3_LOCAL")" 2>/dev/null | grep -v '^$'
}

fusermount3_missing_sysboxfs_rules() {
    local rule
    for rule in "$FUSERMOUNT3_RULE" "$FUSERMOUNT3_UMOUNT_RULE"; do
        # only the allow rule itself counts, not a line that merely contains it (e.g. "deny <rule>")
        fusermount3_local_rules | sed 's/^allow[[:space:]]\+//' | grep -qxF "$rule" || printf '%s\n' "$rule"
    done
}

fusermount3_needs_sysboxfs_rule() {
    fusermount3_profile_enforced && [ -n "$(fusermount3_missing_sysboxfs_rules)" ]
}

check_fusermount3_apparmor() {
    if ! fusermount3_needs_sysboxfs_rule; then
        pf_pass "fusermount3 may mount and unmount sysbox-fs under /var/lib/sysboxfs (no enforced AppArmor profile, or both rules are in $FUSERMOUNT3_LOCAL)."
        return 0
    fi
    pf_fix "The AppArmor profile $FUSERMOUNT3_PROFILE (Ubuntu 26.04) stops sysbox-fs mounting under /var/lib/sysboxfs — every sysbox container fails." \
        "$(self_cmd)   # adds the rules below and reloads the profile" \
        "or by hand: printf '%s\\n' '$FUSERMOUNT3_RULE' '$FUSERMOUNT3_UMOUNT_RULE' | sudo tee -a $FUSERMOUNT3_LOCAL && sudo apparmor_parser -r $FUSERMOUNT3_PROFILE"
}

# sysbox-ce 0.7.1 ships sysbox-fs (10 s) and sysbox-mgr (45 s) start timeouts and no Restart=: a slow boot leaves
# sysbox down until someone restarts it by hand, and the node fails every check meanwhile
SYSBOX_DROPIN_NAME="lium-restart.conf"
install_sysbox_restart_dropins() {
    local svc dir
    for svc in sysbox-fs sysbox-mgr; do
        dir=$(host_path "/etc/systemd/system/${svc}.service.d")
        mkdir -p "$dir"
        printf '%s\n' "[Service]" "TimeoutStartSec=90" "Restart=on-failure" "RestartSec=5" > "$dir/$SYSBOX_DROPIN_NAME"
    done
    systemctl daemon-reload || { fail "systemctl daemon-reload failed after writing the sysbox restart drop-ins."; return 1; }
    ok "sysbox-fs and sysbox-mgr restart on failure and get 90 s to start after a reboot."
}

allow_sysboxfs_in_fusermount3_apparmor() {
    fusermount3_profile_enforced || return 0
    if fusermount3_needs_sysboxfs_rule; then
        mkdir -p "$(dirname "$(host_path "$FUSERMOUNT3_LOCAL")")"
        { echo "# lium: sysbox-fs mounts its FUSE file systems under /var/lib/sysboxfs"; fusermount3_missing_sysboxfs_rules; } \
            >> "$(host_path "$FUSERMOUNT3_LOCAL")"
    fi
    # reload even when the rule was already on disk: an earlier run may have written it and then failed to reload
    apparmor_parser -r "$FUSERMOUNT3_PROFILE" || { fail "Could not reload $FUSERMOUNT3_PROFILE with the sysbox-fs rule."; return 1; }
    ok "AppArmor: fusermount3 may mount sysbox-fs under /var/lib/sysboxfs."
}

nvidia_driver_package() {
    # Blackwell (RTX 50xx, RTX PRO 6000 Blackwell, B200, B300) runs only the open kernel module, and a host already on
    # the open module would otherwise be switched to the closed one by the FIX command. Its PCI ids start at 2900, here
    # without any driver; by name lspci misses them, the lists of Ubuntu 22.04 and 24.04 are older than Blackwell.
    # Display classes only (0300, 0302): an older card's audio function can have an id above 2900
    # A card on vfio-pci belongs to a virtual machine, this host's driver never runs it
    if grep -q "Open Kernel Module" "$(host_path /proc/driver/nvidia/version)" 2>/dev/null \
        || awk 'FNR == 1 {gpu = 0; vm = /^DRIVER=vfio-pci$/} /^PCI_CLASS=30[02]/ {gpu = !vm} gpu && /^PCI_ID=10DE:(29|2[A-F]|[3-9A-F])/ {found = 1} END {exit !found}' \
            "$(host_path /sys/bus/pci/devices)"/*/uevent 2>/dev/null; then
        echo nvidia-driver-580-server-open
    else
        echo nvidia-driver-580-server
    fi
}

apt_candidate() {
    # LC_ALL=C: apt translates "Candidate:". awk ends the pipe so no version (none, no package, no apt-cache) is an
    # empty string, not a failure that set -e would turn into an exit before the fix lines print.
    LC_ALL=C apt-cache policy "$1" 2>/dev/null \
        | awk '$1 == "Candidate:" && $2 ~ /^[0-9]+(\.[0-9]+)+/ { sub(/[^0-9.].*/, "", $2); print $2; exit }'
}

secure_boot_on() { mokutil --sb-state 2>/dev/null | grep -q "SecureBoot enabled"; }

signed_driver_packages() {
    # $1 a driver package. Ubuntu ships the same driver as signed modules, one package per kernel flavour: the names to
    # install instead of the module DKMS builds here. Empty when the installed kernels have none.
    local kernel releases modules=""
    # a saved GRUB entry can boot any installed kernel, and it may have no metapackage
    releases=$(dpkg-query -W -f '${db:Status-Abbrev} ${Package}\n' 'linux-image-*' 2>/dev/null \
        | awk '$1 ~ /^.i$/ && $2 ~ /^linux-image-(unsigned-)?[0-9]/ { sub(/^linux-image-(unsigned-)?/, "", $2); print $2 }')
    for kernel in $(dpkg-query -W -f '${db:Status-Abbrev} ${Package}\n' 'linux-image-*' 2>/dev/null \
        | awk '$1 == "ii" && $2 ~ /^linux-image-[a-z]/ && $2 !~ /unsigned/ { sub(/^linux-image-/, "", $2); print $2 }') $releases; do
        kernel=${1/nvidia-driver/linux-modules-nvidia}-$kernel
        # the fix removes DKMS, so each of these needs signed modules
        [ -n "$(apt_candidate "$kernel")" ] || return 0
        modules="$modules$kernel "
    done
    [ -z "$modules" ] || echo "$modules$1 ${1/driver/dkms}-"
}

driver_fix_lines() {
    # $1 the validators' minimum. A newer driver of another branch can still be below its own branch's floor, so the fix
    # names the minimum's branch, and offers apt's package only when the version apt would install reaches the minimum.
    local required=$1 branch=${1%%.*} pkg candidate fabric="" signed=""
    pkg=$(nvidia_driver_package)
    pkg=${pkg/580/$branch}
    candidate=$(apt_candidate "$pkg")
    # NVSwitch servers (HGX, DGX): CUDA works only while Fabric Manager has the driver's exact version
    command -v nv-fabricmanager &>/dev/null && fabric=1
    if [ -n "$candidate" ] && version3_ge "$candidate" "$required"; then
        # the kernel refuses a module DKMS built here ("Key was rejected by service"): a reboot never loads it
        if secure_boot_on; then signed=$(signed_driver_packages "$pkg"); fi
        echo "sudo apt-get install -y ${signed:-$pkg}${fabric:+ nvidia-fabricmanager-$branch} && sudo reboot   # stop rentals first; apt installs $candidate"
    else
        echo "Install NVIDIA's $branch-branch driver $required or later${fabric:+, and Fabric Manager in the same version,} from your vendor (apt's $pkg is ${candidate:-not available} here), stop rentals first, then reboot."
    fi
    if [ -z "$signed" ] && secure_boot_on; then
        echo "Secure Boot is on and can refuse this driver: turn it off in the BIOS/UEFI setup during that reboot."
    fi
    echo "After the reboot: $(self_cmd --check)"
}

check_nvidia_driver() {
    local driver required fix
    if ! command -v nvidia-smi &>/dev/null; then
        mapfile -t fix < <(driver_fix_lines "$(driver_required_version 0)")
        pf_fix "nvidia-smi not found — no NVIDIA driver installed." "${fix[@]}"
        return 1
    fi
    # nvidia-smi prints its errors on stdout ("Failed to initialize NVML: Driver/library version mismatch"), so only a
    # dotted number counts as a version
    driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
    if ! echo "$driver" | grep -Eq '^[0-9]+(\.[0-9]+)+$' || ! ls "$(host_path /proc/driver/nvidia)" &>/dev/null; then
        if secure_boot_on; then
            mapfile -t fix < <(driver_fix_lines "$(driver_required_version 0)")
            pf_fix "NVIDIA driver is installed but not loaded: Secure Boot is on and refuses a driver built on this machine." "${fix[@]}"
            return 1
        fi
        pf_fix "NVIDIA driver is installed but not loaded (nvidia-smi: ${driver:-no output}; /proc/driver/nvidia $(ls "$(host_path /proc/driver/nvidia)" &>/dev/null && echo present || echo missing))." \
            "sudo reboot   # then check 'nvidia-smi'; if it still fails: sudo dkms autoinstall && sudo reboot"
        return 1
    fi
    required=$(driver_required_version "$driver")
    if version3_ge "$driver" "$required"; then
        pf_pass "NVIDIA driver $driver ($(nvidia-smi --list-gpus 2>/dev/null | grep -c '^GPU') GPU(s))."
        return 0
    fi
    mapfile -t fix < <(driver_fix_lines "$required")
    pf_fix "NVIDIA driver $driver is below $required, the validators' minimum for its branch — an idle node below it is held and earns nothing." \
        "${fix[@]}"
}

# another marketplace's host software can leave the toolkit in this mode; the hook reads the file at every container
# start, so the change needs no Docker restart
TOOLKIT_CDI_MODE='^([[:space:]]*mode[[:space:]]*=[[:space:]]*)"(jit-)?cdi"'

toolkit_in_cdi_mode() { grep -qE "$TOOLKIT_CDI_MODE" "$(host_path /etc/nvidia-container-runtime/config.toml)" 2>/dev/null; }

set_toolkit_mode_auto() {
    toolkit_in_cdi_mode && sed -i -E "s/$TOOLKIT_CDI_MODE/\\1\"auto\"/" "$(host_path /etc/nvidia-container-runtime/config.toml)"
}

check_nvidia_toolkit() {
    local version
    version=$(nvidia-container-cli --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)
    if [ -n "$version" ] && toolkit_in_cdi_mode; then
        pf_fix "NVIDIA container toolkit is in CDI mode — it refuses every container started with --gpus." \
            "$(self_cmd)   # sets the toolkit back to its default, mode = \"auto\""
        return 1
    fi
    if [ -n "$version" ]; then
        pf_pass "NVIDIA container toolkit (nvidia-container-cli $version)."
        return 0
    fi
    pf_fix "NVIDIA container toolkit is not installed — Docker cannot pass GPUs into containers." \
        "$(self_cmd)   # adds NVIDIA's apt repository and installs nvidia-container-toolkit"
}

missing_iptables_modules() {
    local mod missing=""
    for mod in ip_tables iptable_nat iptable_filter; do
        grep -q "^$mod " "$(host_path /proc/modules)" 2>/dev/null && continue
        [ -d "$(host_path "/sys/module/$mod")" ] && continue
        missing="${missing:+$missing }$mod"
    done
    echo "$missing"
}

load_iptables_modules() {
    # install mode does the iptables FIX itself instead of leaving two commands and a re-run to the provider
    [ -n "$(missing_iptables_modules)" ] || return 1
    modprobe -a ip_tables iptable_nat iptable_filter 2>/dev/null || return 1
    [ -z "$(missing_iptables_modules)" ] || return 1
    mkdir -p "$(host_path /etc/modules-load.d)" 2>/dev/null
    printf 'ip_tables\niptable_nat\niptable_filter\n' > "$(host_path /etc/modules-load.d/lium-iptables.conf)"
}

check_iptables_modules() {
    # The validators' Docker-in-Docker probe runs legacy iptables inside the pod; on an nftables
    # host without these modules its dockerd fails with "can't initialize iptables table 'nat'",
    # sshd never starts and the node is scored as having no sysbox (ticket-0309: three reinstalls).
    local missing
    missing=$(missing_iptables_modules)
    if [ -z "$missing" ]; then
        pf_pass "Legacy iptables modules loaded (ip_tables iptable_nat iptable_filter) for the validators' Docker-in-Docker probe."
        return 0
    fi
    pf_fix "Kernel modules $missing are not loaded — the validators' Docker-in-Docker probe needs legacy iptables and reports sysbox missing without them." \
        "sudo modprobe -a ip_tables iptable_nat iptable_filter   # -a: without it modprobe reads the 2nd and 3rd name as parameters of the 1st" \
        "printf 'ip_tables\\niptable_nat\\niptable_filter\\n' | sudo tee /etc/modules-load.d/lium-iptables.conf >/dev/null   # survives reboots"
}

check_total_disk_for_vram() {
    # The validators compare the TOTAL size of the filesystem the executor sees as / (its
    # rootfs lives under Docker's data-root) with total GPU VRAM; free space is not the rule.
    local vram_mib vram_gb data_root total_kb total_gb needed_gb
    command -v nvidia-smi &>/dev/null || { pf_skip "Disk >= ${MIN_DISK_TO_VRAM_RATE}x VRAM — no NVIDIA driver, VRAM unknown."; return 0; }
    # a unified-memory card (DGX Spark GB10) prints [N/A]; the validator's scrape counts the host RAM for it
    vram_mib=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>/dev/null \
        | awk -F', *' -v host_mib="$(awk '/^MemTotal:/ {print int($2 / 1024)}' "$(host_path /proc/meminfo)" 2>/dev/null)" \
            '$1 == "NVIDIA GB10" && $2 !~ /^[0-9]/ {s += host_mib; next} {s += $2} END {print s + 0}')
    [ "${vram_mib:-0}" -gt 0 ] 2>/dev/null || { pf_skip "Disk >= ${MIN_DISK_TO_VRAM_RATE}x VRAM — nvidia-smi reports no GPU memory."; return 0; }
    data_root=$(docker info --format '{{.DockerRootDir}}' 2>/dev/null)
    if [ -z "$data_root" ] || [ ! -d "$data_root" ]; then data_root=/var/lib/docker; fi
    [ -d "$data_root" ] || data_root=/
    total_kb=$(df -Pk "$data_root" 2>/dev/null | awk 'NR == 2 {print $2}')
    [ "${total_kb:-0}" -gt 0 ] 2>/dev/null || { pf_skip "Disk >= ${MIN_DISK_TO_VRAM_RATE}x VRAM — cannot read the filesystem size of $data_root."; return 0; }
    vram_gb=$(awk -v m="$vram_mib" 'BEGIN {printf "%.1f", m / 1024}')
    total_gb=$(awk -v k="$total_kb" 'BEGIN {printf "%.1f", k / 1024 / 1024}')
    needed_gb=$(awk -v v="$vram_gb" -v r="$MIN_DISK_TO_VRAM_RATE" 'BEGIN {printf "%.1f", v * r}')
    # the validator rounds VRAM and disk to 0.1 GB, then compares VRAM x 1.5 unrounded with the disk
    if awk -v t="$total_gb" -v v="$vram_gb" -v r="$MIN_DISK_TO_VRAM_RATE" 'BEGIN {exit !(t >= v * r)}'; then
        pf_pass "Disk ${total_gb} GB on $data_root >= ${needed_gb} GB (${MIN_DISK_TO_VRAM_RATE}x of ${vram_gb} GB VRAM) — idle pay eligible."
        return 0
    fi
    pf_fix "Disk ${total_gb} GB on $data_root is below ${needed_gb} GB (${MIN_DISK_TO_VRAM_RATE}x of ${vram_gb} GB VRAM) — the node is listed but earns nothing while idle." \
        "Add disk, or move Docker's data-root to a filesystem of at least ${needed_gb} GB (\"data-root\" in /etc/docker/daemon.json, then sudo systemctl restart docker)."
}

check_data_root_loop_dio() {
    # DAH-5150: a data-root on a buffered loop image caches every pod write twice; a renter writing ~480 GB/h
    # stalled host writeback, `docker run` hung ~8 minutes and the node was delisted. Direct I/O on that loop
    # fixed it in the lab (worst `docker run` 20 s). A data-root on a real disk is not checked.
    local data_root src loop dio
    data_root=$(docker info --format '{{.DockerRootDir}}' 2>/dev/null)
    if [ -z "$data_root" ] || [ ! -d "$data_root" ]; then data_root=/var/lib/docker; fi
    [ -d "$data_root" ] || data_root=/
    src=$(df -P "$data_root" 2>/dev/null | awk 'NR == 2 {print $1}')
    case "$src" in /dev/loop[0-9]*) loop=${src#/dev/} ;; *) return 0 ;; esac
    dio=$(cat "$(host_path "/sys/block/$loop/loop/dio")" 2>/dev/null)
    if [ "$dio" = 1 ]; then
        pf_pass "Docker's data-root $data_root is on $src with direct I/O."
        return 0
    fi
    pf_fix "Docker's data-root $data_root is on the loop device $src without direct I/O — a rented pod's heavy writes can stall Docker for minutes and the node gets delisted." \
        "With no rental running: sudo losetup --direct-io=on $src" \
        "Keep it across reboots: https://github.com/Datura-ai/lium-io/blob/main/neurons/executor/README.md#docker-data-root-on-a-loop-image, or move the data-root to a real disk."
}

image_dir() {
    # Docker 29's image store keeps the images and the containers' files in /var/lib/containerd, whatever data-root says
    local store
    store=$(host_path /var/lib/containerd)
    if [ -d "$store" ] && docker info --format '{{json .DriverStatus}}' 2>/dev/null | grep -q io.containerd.snapshotter; then
        echo "$store"
    else
        docker info --format '{{.DockerRootDir}}' 2>/dev/null
    fi
}

data_root_should_hold_the_images() {
    # an owner's big disk at Docker's data-root stays empty with that store: the images fill the system disk and VerifyX
    # finds too little room. Turning the store off hides what Docker has, so only while Docker is empty; not on ZFS,
    # which carries Docker's overlay2 only since 2.2 (Ubuntu 22.04 has 2.1)
    local store root held
    store=$(image_dir); root=$(docker info --format '{{.DockerRootDir}}' 2>/dev/null)
    [ -d "$store" ] && [ -d "$root" ] && [ "$store" != "$root" ] || return 1
    held=$(docker ps -aq 2>&1 && docker images -q 2>&1) || return 1   # a listing that failed says nothing about Docker
    [ -z "$held" ] || return 1
    ! compgen -G "$root/containers/*/config.v2.json" >/dev/null || return 1   # containers the other store hides
    # a storage driver the owner pinned for this store (overlayfs) is unknown without it: Docker would not start again
    ! grep -qE -- '"storage-driver"| (-s|--storage-driver)[= ]' <<<"$(cat "$(host_path /etc/docker/daemon.json)" 2>/dev/null
        systemctl show -p ExecStart --value docker 2>/dev/null)" || return 1
    case "$(stat -f -c %T "$root")" in ext2/ext3 | xfs | btrfs) ;; *) return 1 ;; esac
    [ "$(stat -c %d "$root")" != "$(stat -c %d "$store")" ] || return 1
    [ "$(df -Pk "$root" | awk 'NR == 2 {print $4}')" -gt "$(df -Pk "$store" | awk 'NR == 2 {print $4}')" ]
}

check_free_disk_for_node() {
    # VerifyX allocates MIN_FREE_STORAGE_GB on the node's filesystem; before the first `lium mine` the node's images
    # still have to come out of the same free space
    local data_root free_kb free_gb needed_gb remedy spare_gb
    data_root=$(image_dir)
    if [ -z "$data_root" ] || [ ! -d "$data_root" ]; then data_root=/var/lib/docker; fi
    [ -d "$data_root" ] || data_root=/
    free_kb=$(df -Pk "$data_root" 2>/dev/null | awk 'NR == 2 {print $4}')
    [ "${free_kb:-0}" -gt 0 ] 2>/dev/null || { pf_skip "Free disk for the node — cannot read the free space of $data_root."; return 0; }
    free_gb=$(awk -v k="$free_kb" 'BEGIN {printf "%.1f", k / 1024 / 1024}')
    needed_gb=$MIN_FREE_STORAGE_GB
    docker image inspect "$VERIFY_IMAGE" &>/dev/null || needed_gb=$((MIN_FREE_STORAGE_GB + NODE_IMAGES_GB))
    # compare raw KiB: 99.96 GiB rounds to 100.0 for display but is still below 100 GiB
    if [ "$free_kb" -ge $((needed_gb * 1024 * 1024)) ]; then
        pf_pass "Free disk ${free_gb} GB on $data_root >= ${needed_gb} GB for the node's images and the validators' ${MIN_FREE_STORAGE_GB} GB storage test."
        return 0
    fi
    remedy="Use a disk of at least $((MIN_FREE_STORAGE_GB + NODE_IMAGES_GB + 10)) GB, or free space on $data_root. Before any change to Docker's storage, click Pause New Rentals, wait until every rental on the node has ended and 'sudo docker ps -q --filter name=lium-storage-' and 'sudo pgrep -f \"(backup|restore)_storage[.]py\"' print nothing (a backup or restore can outlive its rental), then follow https://docs.lium.io/providers/nodes/docker-storage"
    if [ "$data_root" = "$(host_path /var/lib/containerd)" ]; then
        remedy="$remedy (\"Turn off the containerd image store\": Docker keeps its images in $data_root whatever data-root says)."
    fi
    # Ubuntu Server's installer makes the system volume 100 GiB on any disk over 200 GiB and leaves the rest free
    if [[ "$(df -Pk "$data_root" 2>/dev/null)" == */ubuntu--vg-ubuntu--lv\ * ]]; then
        spare_gb=$(vgs --noheadings --nosuffix --units g -o vg_free ubuntu-vg 2>/dev/null | awk '{printf "%d", $1}')
        if [ $((free_kb + ${spare_gb:-0} * 1024 * 1024)) -ge $((needed_gb * 1024 * 1024)) ]; then
            remedy="Ubuntu Server's installer left ${spare_gb} GB of this disk unused. Give it to the system, nothing is deleted: sudo lvextend -r -l +100%FREE /dev/ubuntu-vg/ubuntu-lv"
        fi
    fi
    pf_fix "Free disk ${free_gb} GB on $data_root is below ${needed_gb} GB — the validators' storage test needs ${MIN_FREE_STORAGE_GB} GB free after the node's images (~${NODE_IMAGES_GB} GB) are pulled, so \`lium mine\` would fail at validation." \
        "$remedy"
}

resolve_preflight_ports() {
    # "<executor> <ssh> <executor assumed 0/1> <ssh assumed 0/1>": the environment, else the executor .env next to
    # this script, else one under the current directory (piped from curl there is no file next to the script),
    # else the defaults, marked assumed because the provider may run the executor on another port
    local env_file="" candidate
    for candidate in "$([ -f "$0" ] && dirname "$0")/.env" "$PWD/neurons/executor/.env" "$PWD/.env"; do
        [ "$candidate" != "/.env" ] && grep -qs '^EXTERNAL_PORT=' "$candidate" && { env_file=$candidate; break; }
    done
    if [ -z "${EXECUTOR_PORT:-}" ] && [ -n "$env_file" ]; then
        EXECUTOR_PORT=$(sed -n 's/^EXTERNAL_PORT=\([0-9]*\).*/\1/p' "$env_file" | head -1)
    fi
    if [ -z "${SSH_PORT:-}" ] && [ -n "$env_file" ]; then
        SSH_PORT=$(sed -n 's/^SSH_PORT=\([0-9]*\).*/\1/p' "$env_file" | head -1)
    fi
    echo "${EXECUTOR_PORT:-8080} ${SSH_PORT:-2200} $([ -n "${EXECUTOR_PORT:-}" ] && echo 0 || echo 1) $([ -n "${SSH_PORT:-}" ] && echo 0 || echo 1)"
}

port_listener() {
    # the process listening on TCP $1, e.g. 'users:(("sshd",pid=812,fd=3))'; empty when the port is free
    ss -Hltnp "sport = :$1" 2>/dev/null | awk '{print $NF}' | head -1
}

port_container() {
    # the container that publishes TCP $1 (a docker-proxy listener belongs to one); empty when none does
    docker ps --filter "publish=$1" --format '{{.Names}}' 2>/dev/null | head -1
}

ufw_blocks_port() {
    # true when ufw is active and no inbound ALLOW rule covers TCP $1 (single port or lo:hi range)
    local status
    status=$(ufw status 2>/dev/null) || return 1
    echo "$status" | grep -q '^Status: active' || return 1
    ! echo "$status" | awk -v p="$1" '
        {
            # "ALLOW", "ALLOW IN", "… on eth0 ALLOW" open the port; "ALLOW OUT" / "ALLOW FWD" (ufw route) do not
            allow = 0; for (i = 2; i <= NF; i++) if ($i == "ALLOW") { if ($(i+1) == "OUT" || $(i+1) == "FWD") next; allow = 1 }
            if (!allow) next
            split($1, spec, "/"); if (spec[2] != "" && spec[2] != "tcp") next
            n = split(spec[1], range, ":")
            if ((n == 1 && range[1] == p) || (n == 2 && range[1] + 0 <= p + 0 && p + 0 <= range[2] + 0)) found = 1
        }
        END { exit !found }'
}

check_ports() {
    local ports p listener container label is_default_port has_fix=0
    read -r -a ports <<< "$(resolve_preflight_ports)"
    command -v ss &>/dev/null || { pf_skip "Ports — 'ss' (iproute2) is missing, cannot tell what listens."; return 0; }
    for p in "${ports[0]}:executor:${ports[2]}" "${ports[1]}:SSH:${ports[3]}"; do
        is_default_port=${p##*:} p=${p%:*}
        label=${p#*:} p=${p%%:*}
        listener=$(port_listener "$p")
        container=""
        if [ -n "$listener" ] && echo "$listener" | grep -Eq 'docker-proxy|dockerd'; then
            container=$(port_container "$p")
            case "$container" in
                executor-*|executor_*) ;;   # the executor itself, from an earlier install
                *) if [ "$is_default_port" = 1 ]; then
                       pf_skip "TCP $p (default $label port, assumed: no .env found) is published by container ${container:-unknown}. If your executor uses another port, re-run with EXECUTOR_PORT=<port> SSH_PORT=<port> to check that one instead."
                       continue
                   fi
                   pf_fix "TCP $p ($label port) is published by container ${container:-unknown} — the executor cannot bind it." \
                       "docker stop ${container:-<name>}, or choose another port (EXTERNAL_PORT / SSH_PORT in neurons/executor/.env) and open it instead."
                   has_fix=1
                   continue ;;
            esac
        elif [ -n "$listener" ] && [ "$is_default_port" = 1 ]; then
            pf_skip "TCP $p (default $label port, assumed: no .env found) is in use by $listener. If your executor uses another port, re-run with EXECUTOR_PORT=<port> SSH_PORT=<port> to check that one instead."
            continue
        elif [ -n "$listener" ]; then
            pf_fix "TCP $p ($label port) is already in use by $listener — the executor cannot bind it." \
                "Stop that process, or choose another port (EXTERNAL_PORT / SSH_PORT in neurons/executor/.env) and open it instead."
            has_fix=1
            continue
        fi
        if ufw_blocks_port "$p"; then
            pf_fix "TCP $p ($label port) has no inbound allow rule in the active ufw — open it for the validators." "sudo ufw allow $p/tcp"
            has_fix=1
            continue
        fi
        if [ -n "$container" ]; then
            pf_pass "TCP $p ($label port) is served by the executor ($container) and not blocked by ufw."
        else
            pf_pass "TCP $p ($label port) is free and not blocked by ufw."
        fi
    done
    echo "         Cloud firewalls and routers are outside this host: after 'docker compose up', from ANY other machine run"
    echo "           nc -vz <this host's public IP> ${ports[0]} ${ports[1]}    # both must say 'succeeded'"
    return $has_fix
}

check_sysbox() {
    # installed, registered as a Docker runtime, and a container starts under it (the docs' probe)
    if ! command -v sysbox-runc &>/dev/null; then
        pf_fix "sysbox-runc is not installed — validators reject a node without it." "$(self_cmd)"
        return 1
    fi
    docker ps &>/dev/null || { pf_skip "sysbox-runc — Docker is not running."; return 0; }
    if ! docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q sysbox-runc; then
        pf_fix "sysbox-runc is installed but not registered in Docker's runtimes." \
            "$(self_cmd)   # writes the runtime into /etc/docker/daemon.json and restarts Docker"
        return 1
    fi
    if ! docker run --rm --runtime=sysbox-runc alpine echo ok &>/dev/null; then
        pf_fix "sysbox-runc is registered but 'docker run --rm --runtime=sysbox-runc alpine echo ok' fails." \
            "$(self_cmd)   # re-applies the Docker 29 settings and re-verifies; then: journalctl -u sysbox-mgr --no-pager -n 20"
        return 1
    fi
    local installed
    installed=$(sysbox_runc_version || true)
    if [ -n "$installed" ] && ! version3_ge "$installed" "$SYSBOX_VERSION"; then
        pf_fix "sysbox-runc $installed is older than $SYSBOX_VERSION, the version this installer pins." \
            "$(self_cmd)   # upgrades Sysbox; it refuses to run while the node has a rental"
        return 1
    fi
    local svc
    for svc in sysbox-fs sysbox-mgr; do
        if [ ! -f "$(host_path "/etc/systemd/system/${svc}.service.d/$SYSBOX_DROPIN_NAME")" ]; then
            pf_fix "$svc has no restart-on-failure drop-in: after a slow reboot Sysbox can stay down." \
                "$(self_cmd)   # adds the drop-ins; restarts no service"
            return 1
        fi
    done
    pf_pass "sysbox-runc ${installed:-installed} runs a container."
}

# ── vloopback: size-limited volumes ─────────────────────
# ticket-0331 (22 Sep 2026): pods with a vloopback volume failed at start while the validators' storage check
# passed. Install mode sets the plugin up the way the validators' rental path installs it and then mounts a
# real volume into a sysbox container; --check only reports. VLOOPBACK_REASON carries the cause of the last failure, VLOOPBACK_CHANGED what install mode changed.

vloopback_plugin_state() {
    # true / false / absent; a missing plugin makes `docker plugin inspect` print a blank line before it fails
    (timeout "$VLOOPBACK_CLEANUP_TIMEOUT" docker plugin inspect --format '{{.Enabled}}' "$VLOOPBACK_PLUGIN" 2>/dev/null \
        || echo absent) | tail -n 1
}

vloopback_plugin_data_dir() {
    timeout "$VLOOPBACK_CLEANUP_TIMEOUT" docker plugin inspect --format '{{range .Settings.Env}}{{println .}}{{end}}' "$VLOOPBACK_PLUGIN" 2>/dev/null \
        | sed -n 's/^DATA_DIR=//p' | head -1
}

vloopback_last_line() { grep . | tail -n 1; }

ensure_vloopback_plugin() {
    # the fix support sent by hand, idempotent: installed, DATA_DIR absolute, enabled. A plugin that already
    # has an absolute DATA_DIR keeps it (the validators never reinstall an enabled plugin either).
    local root state data_dir wanted out
    VLOOPBACK_CHANGED="" VLOOPBACK_REASON=""
    root=$(timeout "$VLOOPBACK_CLEANUP_TIMEOUT" docker info --format '{{.DockerRootDir}}' 2>/dev/null)
    case "$root" in
        /*) ;;
        *) VLOOPBACK_REASON="Docker reports the data-root '${root}', not an absolute path (docker info --format '{{.DockerRootDir}}')."
           return 1 ;;
    esac
    # <DockerRootDir>/loopback: the DATA_DIR the validators' rental path passes today (create_local_volume)
    wanted="${root%/}/loopback"
    state=$(vloopback_plugin_state)
    if [ "$state" = "absent" ]; then
        out=$(timeout "$VLOOPBACK_INSTALL_TIMEOUT" docker plugin install "$VLOOPBACK_PLUGIN_IMAGE" --alias "$VLOOPBACK_PLUGIN" \
            --grant-all-permissions "DATA_DIR=$wanted" 2>&1) || {
            [ -n "$out" ] || out="timed out after ${VLOOPBACK_INSTALL_TIMEOUT}s"
            VLOOPBACK_REASON="docker plugin install $VLOOPBACK_PLUGIN_IMAGE failed: $(echo "$out" | vloopback_last_line)"
            return 1
        }
        VLOOPBACK_CHANGED="installed the $VLOOPBACK_PLUGIN plugin with DATA_DIR=$wanted"
        return 0
    fi
    data_dir=$(vloopback_plugin_data_dir)
    case "$data_dir" in
        /*) ;;
        *)
            # changing the plugin under a running pod would pull its disk away; the executor is stopped
            # by now, so a hung docker or a rental returns through the caller's restart, never exits
            out=$(timeout "$VLOOPBACK_CLEANUP_TIMEOUT" docker ps -a --filter "name=pod_" --format '{{.Names}}' 2>&1) || {
                [ -n "$out" ] || out="timed out after ${VLOOPBACK_CLEANUP_TIMEOUT}s"
                VLOOPBACK_REASON="could not check for rentals before changing the $VLOOPBACK_PLUGIN plugin: $(echo "$out" | vloopback_last_line)"
                return 1
            }
            out=$(echo "$out" | grep .)
            [ -z "$out" ] || {
                VLOOPBACK_REASON="rentals found (${out//$'\n'/ }); the $VLOOPBACK_PLUGIN plugin's DATA_DIR '${data_dir}' is not changed under them. Run the installer again with no rental on the node."
                return 1
            }
            if [ "$state" = "true" ]; then
                out=$(timeout "$VLOOPBACK_CLEANUP_TIMEOUT" docker plugin disable "$VLOOPBACK_PLUGIN" 2>&1) || {
                    [ -n "$out" ] || out="timed out after ${VLOOPBACK_CLEANUP_TIMEOUT}s"
                    VLOOPBACK_REASON="the $VLOOPBACK_PLUGIN plugin has DATA_DIR '${data_dir}' and cannot be disabled to change it: $(echo "$out" | vloopback_last_line)"
                    return 1
                }
            fi
            out=$(timeout "$VLOOPBACK_CLEANUP_TIMEOUT" docker plugin set "$VLOOPBACK_PLUGIN" "DATA_DIR=$wanted" 2>&1) || {
                [ -n "$out" ] || out="timed out after ${VLOOPBACK_CLEANUP_TIMEOUT}s"
                VLOOPBACK_REASON="docker plugin set $VLOOPBACK_PLUGIN DATA_DIR=$wanted failed: $(echo "$out" | vloopback_last_line)"
                return 1
            }
            VLOOPBACK_CHANGED="set the $VLOOPBACK_PLUGIN plugin's DATA_DIR from '${data_dir}' to $wanted"
            state=false
            ;;
    esac
    if [ "$state" != "true" ]; then
        out=$(timeout "$VLOOPBACK_CLEANUP_TIMEOUT" docker plugin enable "$VLOOPBACK_PLUGIN" 2>&1) || {
            [ -n "$out" ] || out="timed out after ${VLOOPBACK_CLEANUP_TIMEOUT}s"
            VLOOPBACK_REASON="docker plugin enable $VLOOPBACK_PLUGIN failed: $(echo "$out" | vloopback_last_line)"
            return 1
        }
        VLOOPBACK_CHANGED="${VLOOPBACK_CHANGED:-enabled the $VLOOPBACK_PLUGIN plugin}"
    fi
}

vloopback_remove_test_objects() {
    # the test container first: a `docker run` killed by its timeout leaves it running with the volume attached
    local out
    timeout "$VLOOPBACK_CLEANUP_TIMEOUT" docker rm -f "$VLOOPBACK_TEST_NAME" &>/dev/null || true
    out=$(timeout "$VLOOPBACK_CLEANUP_TIMEOUT" docker volume rm -f "$VLOOPBACK_TEST_NAME" 2>&1) || {
        [ -n "$out" ] || out="timed out after ${VLOOPBACK_CLEANUP_TIMEOUT}s"
        echo "$out" | vloopback_last_line
        return 1
    }
}

vloopback_mount_test() {
    # what a rental with a disk limit does: create a volume, mount it into a sysbox container, write and read
    # a file, unmount (the container exits), remove the volume. Container and volume share one name; they are
    # removed whatever step failed, and by the EXIT trap when the script is interrupted.
    local mountpoint out rc=0 run_rc remove_error
    VLOOPBACK_REASON=""
    VLOOPBACK_TEST_NAME="lium_vloopback_check_$$"
    out=$(timeout "$VLOOPBACK_CLEANUP_TIMEOUT" docker volume create -d "$VLOOPBACK_PLUGIN" -o size=1G "$VLOOPBACK_TEST_NAME" 2>&1) || {
        [ -n "$out" ] || out="timed out after ${VLOOPBACK_CLEANUP_TIMEOUT}s"
        VLOOPBACK_REASON="docker volume create -d $VLOOPBACK_PLUGIN -o size=1G failed: $(echo "$out" | vloopback_last_line)"
        rc=1
    }
    if [ "$rc" -eq 0 ]; then
        mountpoint=$(timeout "$VLOOPBACK_CLEANUP_TIMEOUT" docker volume inspect --format '{{.Mountpoint}}' "$VLOOPBACK_TEST_NAME" 2>/dev/null)
        case "$mountpoint" in
            /*) ;;
            *) VLOOPBACK_REASON="the $VLOOPBACK_PLUGIN plugin reports the Mountpoint '${mountpoint}', not an absolute path; Docker cannot mount it into a container."
               rc=1 ;;
        esac
    fi
    if [ "$rc" -eq 0 ]; then
        out=$(timeout "$VLOOPBACK_RUN_TIMEOUT" docker run --rm --name "$VLOOPBACK_TEST_NAME" --runtime=sysbox-runc \
            -v "$VLOOPBACK_TEST_NAME:/lium-vol" "$VERIFY_IMAGE" \
            sh -c 'echo lium-vloopback-ok > /lium-vol/probe && cat /lium-vol/probe' 2>&1) && run_rc=0 || run_rc=$?
        if [ "$run_rc" -ne 0 ] || ! echo "$out" | grep -qx 'lium-vloopback-ok'; then
            # the token alone is not a pass: the container must also exit cleanly, as the validator's scrape requires
            if [ "$run_rc" -eq 124 ]; then out="the container did not finish within ${VLOOPBACK_RUN_TIMEOUT}s"
            elif [ "$run_rc" -ne 0 ] && echo "$out" | grep -qx 'lium-vloopback-ok'; then out="the container exited with status $run_rc"
            fi
            VLOOPBACK_REASON="a $VLOOPBACK_PLUGIN volume does not mount into a sysbox container: $(echo "$out" | vloopback_last_line)"
            rc=1
        fi
    fi
    if ! remove_error=$(vloopback_remove_test_objects); then
        [ "$rc" -ne 0 ] || VLOOPBACK_REASON="the test volume $VLOOPBACK_TEST_NAME did not unmount and remove: $remove_error"
        rc=1
    fi
    VLOOPBACK_TEST_NAME=""
    return "$rc"
}

# a size=1g container must see a root of at most this many KiB, the same proof as the executor's storage probe
STORAGE_PROBE_MAX_ROOT_KIB=$((2 * 1024 * 1024))

vloopback_storage_opt_unsupported() {
    # the executor's storage probe without the GPU: a node whose Docker refuses --storage-opt, or accepts it and does
    # not apply it (the containerd snapshotter ignores it, so the container sees the whole host disk), is rented
    # without a container disk limit, and the validator installs the volume plugin its rentals use itself. A timeout or
    # any other error leaves the plugin repair and mount test to run.
    local out kib
    if out=$(timeout "$VLOOPBACK_CLEANUP_TIMEOUT" docker run --rm --storage-opt size=1g "$VERIFY_IMAGE" df -kP / 2>&1); then
        kib=$(echo "$out" | awk 'NF { last = $2 } END { print last }')
        case "$kib" in ''|*[!0-9]*) return 0 ;; esac   # no size read: not proven
        [ "$kib" -gt "$STORAGE_PROBE_MAX_ROOT_KIB" ]
        return
    fi
    echo "$out" | grep -qi -e 'storage-opt' -e 'storage opt'
}

VLOOPBACK_NOT_USED="Docker here does not apply --storage-opt, so a rental's container has no disk limit. The validator installs the volume plugin its rentals use itself."
# a renter filling an uncapped disk fills the Docker data-root and takes the host down; validators score such a node 0
STORAGE_LIMIT_MISSING="Docker here cannot limit a container's disk (needs overlay2 on xfs mounted with pquota, not the containerd image store; a size=1g container must see a root of about 1 GiB in df -kP /); one renter can fill it and take the node down."
# the portal install puts lium in ~/.local/bin, which sudo does not search
STORAGE_LIMIT_FIX='sudo "$HOME/.local/bin/lium" gpu-splitting setup --device <spare disk>   # guide: https://docs.lium.io/providers/nodes/docker-storage'

check_vloopback() {
    # --check: report the plugin, change nothing but the test volume the mount test creates and removes
    local state data_dir
    docker ps &>/dev/null || { pf_skip "vloopback volumes — Docker is not running."; return 0; }
    if ! docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q sysbox-runc; then
        pf_skip "vloopback volumes — the test mounts one into a sysbox container, and sysbox-runc is not registered yet."
        return 0
    fi
    if ! docker image inspect "$VERIFY_IMAGE" &>/dev/null; then
        pf_skip "vloopback volumes — the test runs $VERIFY_IMAGE, which is not on this host yet (install mode pulls it)."
        return 0
    fi
    ! vloopback_storage_opt_unsupported || { pf_fix "$STORAGE_LIMIT_MISSING" "$STORAGE_LIMIT_FIX"; return 1; }
    [ "$SYSBOX_ARCH" != arm64 ] || { pf_skip "vloopback volumes — $VLOOPBACK_ARM64_SKIP"; return 0; }
    state=$(vloopback_plugin_state)
    if [ "$state" = "absent" ]; then
        pf_fix "The $VLOOPBACK_PLUGIN volume plugin is not installed; the mount test cannot run until it is." \
            "$(self_cmd)   # installs it with DATA_DIR=<Docker data-root>/loopback and tests a volume in a sysbox container"
        return 1
    fi
    data_dir=$(vloopback_plugin_data_dir)
    case "$data_dir" in
        /*) ;;
        *) pf_fix "The $VLOOPBACK_PLUGIN plugin's DATA_DIR is '${data_dir}', not an absolute path — the plugin refuses to start with it." \
               "$(self_cmd)   # sets DATA_DIR=<Docker data-root>/loopback and tests a volume in a sysbox container; stop rentals first"
           return 1 ;;
    esac
    if [ "$state" != "true" ]; then
        pf_fix "The $VLOOPBACK_PLUGIN volume plugin is not enabled; the mount test cannot run until it is." \
            "docker plugin enable $VLOOPBACK_PLUGIN"
        return 1
    fi
    if ! vloopback_mount_test; then
        pf_fix "vloopback volumes fail on this host: $VLOOPBACK_REASON" "See $VLOOPBACK_DOC_URL"
        return 1
    fi
    pf_pass "vloopback plugin (DATA_DIR=$data_dir): a 1 GB volume mounts, takes a write and unmounts in a sysbox container."
}

fail_vloopback() {
    fail "Size-limited volumes (vloopback) do not work on this host: $VLOOPBACK_REASON"
    fail "Rentals with a disk limit cannot start here until this is fixed. What to do: $VLOOPBACK_DOC_URL"
}

setup_vloopback() {
    # install mode: the plugin fix, then the mount test; on a failure the caller prints fail_vloopback
    ! vloopback_storage_opt_unsupported || { ok "vloopback: skipped. $VLOOPBACK_NOT_USED"; warn "$STORAGE_LIMIT_MISSING Fix: $STORAGE_LIMIT_FIX"; return 0; }
    [ "$SYSBOX_ARCH" != arm64 ] || { warn "vloopback: skipped on aarch64: $VLOOPBACK_ARM64_SKIP"; return 0; }
    ensure_vloopback_plugin || return 1
    [ -z "$VLOOPBACK_CHANGED" ] || ok "vloopback: $VLOOPBACK_CHANGED."
    vloopback_mount_test || return 1
    ok "vloopback: a size-limited volume mounts, takes a write and unmounts in a sysbox container."
}

preflight_summary() {
    echo ""
    echo "  Preflight: $PREFLIGHT_PASS PASS, $PREFLIGHT_FIX FIX, $PREFLIGHT_SKIP SKIP."
    [ "$PREFLIGHT_FIX" -eq 0 ]
}

preflight_blocking() {
    # what sysbox itself needs before it can go on this host: x86_64 or aarch64 (the .debs), a kernel with
    # ID-mapped mounts (or the override), Docker installed and running (the runtime is registered in its
    # daemon.json and it is restarted). Returns 1 when any of them is a FIX; install mode stops there.
    local fixes_before=$PREFLIGHT_FIX
    PREFLIGHT_FIRST_FIX=""
    check_arch || true
    check_kernel || true
    check_docker || true
    [ "$PREFLIGHT_FIX" -eq "$fixes_before" ] && return 0
    # an unattended run's outcome line says which requirement refused it, not only its exit code
    LAST_FAIL="preflight_refused $PREFLIGHT_FIRST_FIX"
    return 1
}

preflight_advisory() {
    # what the validators need once the node runs; sysbox installs without any of it and the node cannot be
    # listed at all without sysbox, so a FIX here prints the fix and install mode goes on
    check_nvidia_driver || true
    check_iptables_modules || true
    check_total_disk_for_vram || true
    check_free_disk_for_node || true
    check_data_root_loop_dio || true
    check_ports || true
}

preflight_reminder() {
    # after a successful install: the advisory FIX lines are far up the screen by now
    [ "$PREFLIGHT_FIX" -gt 0 ] || return 0
    warn "The preflight printed $PREFLIGHT_FIX FIX line(s) at the top. Run those commands, then: $(self_cmd --check)"
}

preflight_stack() {
    # what this script installs: reported in --check mode, done in install mode
    check_nvidia_toolkit || true
    check_docker_features || true
    check_fuse3 || true
    check_fusermount3_apparmor || true
    check_sysbox || true
    check_vloopback || true
}


# sourced by the tests: functions only, nothing below runs
if [ -n "${SYSBOX_SETUP_LIB:-}" ]; then
    return 0
fi

CHECK_MODE_OPTION=""
case "${1:-}" in
    "") ;;
    --check) CHECK_MODE_OPTION="--check" ;;
    --upgrade-sysbox) UNATTENDED_UPGRADE=true ;;
    --install-layer-reset)
        # DAH-6804: what the validator runs on Sysbox hosts whose layer reset is missing or old. Installs the unit and
        # Docker's drop-in only: never runs the reset, never restarts Docker, so running pods are not touched. One
        # result line for the validator. Without python3 the unit's ExecStart could never work, and without systemd
        # nothing would ever run the unit (the install failed at its daemon-reload on every check), so it installs
        # nothing there.
        if [ "$(id -u)" != 0 ]; then echo "layer_reset_skipped not_root"
        elif [ ! -x /usr/bin/python3 ]; then echo "layer_reset_skipped no_python3"
        elif ! command -v sysbox-runc >/dev/null 2>&1; then echo "layer_reset_skipped no_sysbox"
        elif ! command -v systemctl >/dev/null 2>&1; then echo "layer_reset_skipped no_systemd"
        else
            # the failing step and the last line it wrote to stderr: one line, printable, bounded
            err=$(mktemp) || { echo "layer_reset_failed install mktemp"; exit 0; }
            LAYER_RESET_FAILED_STEP=""
            if shift_sysbox_layers_back_at_boot >/dev/null 2>"$err"; then echo "layer_reset_installed $LAYER_RESET_VERSION"
            else
                why=$(grep -v '^[[:space:]]*$' "$err" | tail -n 1 | tr -d '\n' | tr -c '[:print:]' ' ' | cut -c1-120)
                echo "layer_reset_failed ${LAYER_RESET_FAILED_STEP:-install} $why"
            fi
            rm -f "$err"
        fi
        exit 0
        ;;
    --remove-layer-reset)
        # DAH-7052: what the validator runs on hosts with the layer reset when its rollout is set to remove. One result
        # line, like --install-layer-reset; never stops or restarts Docker, never runs the reset.
        if [ "$(id -u)" != 0 ]; then echo "layer_reset_skipped not_root"
        else
            # `|| rc=$?`: under `set -e` a bare failing call would end the script before it answers
            rc=0; remove_layer_reset >/dev/null 2>&1 || rc=$?
            case $rc in
                0) echo "layer_reset_removed" ;;
                3) echo "layer_reset_failed recovery_needed" ;;
                *) echo "layer_reset_failed remove" ;;
            esac
        fi
        exit 0
        ;;
    --install-runtime-wrapper)
        # DAH-7354: what the validator runs where lium-sysbox-runc is missing or old (SYSBOX_RUNTIME_WRAPPER_INSTALL). Also
        # (re)installs the boot-time layer reset, whose --bundle mode the wrapper runs. Docker is reloaded, never
        # restarted, so running pods are not touched. One result line for the validator.
        if [ "$(id -u)" != 0 ]; then echo "runtime_wrapper_skipped not_root"
        elif [ ! -x /usr/bin/python3 ]; then echo "runtime_wrapper_skipped no_python3"
        elif ! command -v sysbox-runc >/dev/null 2>&1; then echo "runtime_wrapper_skipped no_sysbox"
        elif ! command -v systemctl >/dev/null 2>&1; then echo "runtime_wrapper_skipped no_systemd"
        else
            err=$(mktemp) || { echo "runtime_wrapper_failed install mktemp"; exit 0; }
            LAYER_RESET_FAILED_STEP=""
            if install_sysbox_runtime_wrapper >/dev/null 2>"$err"; then
                echo "runtime_wrapper_installed $SYSBOX_RUNTIME_WRAPPER_VERSION"
            else
                why=$(grep -v '^[[:space:]]*$' "$err" | tail -n 1 | tr -d '\n' | tr -c '[:print:]' ' ' | cut -c1-120)
                echo "runtime_wrapper_failed ${LAYER_RESET_FAILED_STEP:-install} $why"
            fi
            rm -f "$err"
        fi
        exit 0
        ;;
    --remove-runtime-wrapper)
        # DAH-7354: the rollback (SYSBOX_RUNTIME_WRAPPER_INSTALL=remove): Docker's sysbox-runc runtime path as before the
        # install and a Docker reload; the wrapper's files stay for the containers created through it, and so does the
        # boot-time layer reset. One result line.
        if [ "$(id -u)" != 0 ]; then echo "runtime_wrapper_skipped not_root"
        elif remove_sysbox_runtime_wrapper >/dev/null 2>&1; then echo "runtime_wrapper_removed"
        else echo "runtime_wrapper_failed remove"; fi
        exit 0
        ;;
    -h|--help)
        echo "Usage: sudo bash nvidia_docker_sysbox_setup.sh [--check | --install-layer-reset | --remove-layer-reset | --install-runtime-wrapper | --remove-runtime-wrapper]"
        echo "  (no option)  preflight the host, then install sysbox + NVIDIA container toolkit, configure Docker, verify;"
        echo "               a FIX on root, architecture, kernel or Docker stops the install, any other FIX is printed and the install goes on;"
        echo "               then sets up the vloopback volume plugin and mounts a test volume into a sysbox container (exit 1 if it fails)"
        echo "  --check      preflight only: host requirements and what this script installs, PASS/FIX per line, exit 1 on any FIX"
        echo "  --install-layer-reset  only (re)install the boot-time layer reset unit; runs no reset, restarts nothing"
        echo "  --remove-layer-reset   only remove the boot-time layer reset unit and Docker's drop-in; restarts nothing"
        echo "  --install-runtime-wrapper  only (re)install lium-sysbox-runc as Docker's sysbox-runc runtime; reloads Docker, restarts nothing"
        echo "  --remove-runtime-wrapper   only point Docker's sysbox-runc runtime back at sysbox-runc; reloads Docker"
        echo "Env: SYSBOX_SKIP_KERNEL_CHECK=1, EXECUTOR_PORT, SSH_PORT (see the header of this script)"
        exit 0
        ;;
    *)  fail "Unknown option: $1 (use --check, --upgrade-sysbox, --install-layer-reset, --remove-layer-reset, --install-runtime-wrapper, --remove-runtime-wrapper or --help)"; exit 2 ;;
esac

if [ "$UNATTENDED_UPGRADE" = true ]; then
    unattended_upgrade_gate || exit 0
fi

# ── 1. Pre-flight ────────────────────────────────────────

if [ -n "$CHECK_MODE_OPTION" ]; then
    echo -e "\n${B}Preflight${N} — host requirements, then what this script installs"
    # without root nothing else is checked: every other check reads Docker's socket or the process table
    if check_root; then
        preflight_blocking || true
        preflight_advisory
        preflight_stack
    fi
    preflight_summary && exit 0
    # every FIX line above carries its own command; the installer is one of them, never all of them
    echo "  Fix the lines above, then re-run: $(self_cmd "$CHECK_MODE_OPTION")"
    exit 1
fi

step 1 7 "Pre-flight checks"

if ! check_root || ! preflight_blocking; then
    check_nvidia_driver || true   # its FIX line has the reboot that the kernel's FIX line leaves out
    preflight_summary || true
    echo "  Fix the lines above and re-run. Nothing was installed."
    exit 1
fi
preflight_advisory
preflight_summary || echo "  The FIX lines above do not stop the install: the node is not listed at all without sysbox. Run those commands afterwards."

echo -e "\n  This will install sysbox, configure Docker, restart Docker, and verify."
if [ -t 0 ]; then
    read -rp "  Continue? [Y/n]: " c; [ "$c" = "n" ] || [ "$c" = "N" ] && { ok "Aborted."; exit 0; }
fi

if load_iptables_modules; then
    ok "Loaded the iptables modules (ip_tables iptable_nat iptable_filter) and made them load at boot."
    PREFLIGHT_FIX=$((PREFLIGHT_FIX - 1))
fi

# before "Already working?": its GPU test starts a container with --gpus
if set_toolkit_mode_auto; then
    ok "Set the NVIDIA container toolkit back from CDI mode to mode = \"auto\"."
fi

# before "Already working?": a host that already runs pods needs it most, and that path exits early
keep_needrestart_off_the_container_runtime && ok "apt (needrestart) never restarts sysbox, Docker, containerd or the NVIDIA fabric manager." \
    || warn "Could not write /etc/needrestart/conf.d/lium-container-runtime.conf; apt upgrades may restart sysbox under pods."

shift_sysbox_layers_back_at_boot && ok "After an unclean stop, each pod's files are shifted back at boot before Docker starts it." \
    || [ "$LAYER_RESET_FAILED_STEP" = containers-link ] || warn "Could not install lium-sysbox-layer-reset.service; after a power loss rented pods may lose sudo and apt."

create_nvidia_device_nodes_before_docker && ok "At boot the NVIDIA device nodes are made before Docker starts the pods." \
    || warn "Could not install lium-nvidia-device-nodes.service; after a reboot a pod may fail to start (missing /dev/nvidiaN)."

# before "Already working?" and its active-rental and image exits: a host whose profile already exists may hold a
# hand-added mount-only rule. Only appends missing rules and reloads the profile, so it is safe under rentals; the
# call after fuse3 is installed covers a profile that appears only then.
allow_sysboxfs_in_fusermount3_apparmor || exit 1

# ── 2. Already working? ─────────────────────────────────

INSTALLED_SYSBOX=$(sysbox_runc_version || true)
SYSBOX_UP_TO_DATE=false
if [ -n "$INSTALLED_SYSBOX" ] && ! version3_ge "$INSTALLED_SYSBOX" "$SYSBOX_VERSION"; then
    warn "Sysbox $INSTALLED_SYSBOX is installed; upgrading to $SYSBOX_VERSION."
elif command -v sysbox-runc &>/dev/null; then
    SYSBOX_UP_TO_DATE=true
fi

if [ "$SYSBOX_UP_TO_DATE" = true ] && docker info 2>/dev/null | grep -q sysbox-runc; then
    # pull first: without the image the real test cannot run and the host would be judged on kernel version alone
    if ! docker image inspect "$VERIFY_IMAGE" &>/dev/null; then
        abort_on_active_rentals
        echo "  Pulling $VERIFY_IMAGE to test the current setup..."
        docker pull "$VERIFY_IMAGE" &>/dev/null || true
    fi
    if docker run --rm --runtime=sysbox-runc --gpus all "$VERIFY_IMAGE" nvidia-smi &>/dev/null; then
        install_sysbox_restart_dropins || exit 1   # safe under rentals: no service restarts
        setup_vloopback || { fail_vloopback; exit 1; }
        if [ -n "$VLOOPBACK_CHANGED" ]; then
            ok "Sysbox is already working."
        else
            ok "Sysbox is already working. Nothing to do."
        fi
        preflight_reminder
        exit 0
    fi
fi

# Reached only when the real GPU test above did not pass, so a working host is never rejected here.
# The preflight already settled the kernel version, so a "no" from sysbox-mgr points at the
# filesystem under Docker's data-root or at sysbox-mgr's own configuration.
if [ "${SYSBOX_SKIP_KERNEL_CHECK:-0}" = "1" ]; then
    warn "SYSBOX_SKIP_KERNEL_CHECK=1 — installing without the ID-mapped mounts check."
elif [ "$(sysbox_idmapped_report)" = "no" ]; then
    fail_no_idmapped
    exit 1
fi

SKIP_INSTALL=false
[ "$SYSBOX_UP_TO_DATE" = true ] && SKIP_INSTALL=true && warn "Sysbox installed but not working. Reconfiguring..."
# before anything is stopped: apt refuses to replace a held package, and the hold is the provider's to lift
if [ "$SKIP_INSTALL" = false ] && apt-mark showhold 2>/dev/null | grep -x sysbox-ce >/dev/null; then
    fail "sysbox-ce is on hold in apt. Run 'sudo apt-mark unhold sysbox-ce', then run this again. Nothing was changed."
    exit 1
fi
# the wait for another apt belongs here too: with the executor down it would be downtime. Any other error of
# `check` is left to the install below, which can repair a missing dependency
if ! apt_install check -qq; then
    if apt_locked; then
        fail "Another program still uses apt after 5 minutes. Run this again when it is done. Nothing was changed. ($LAST_FAIL)"
        exit 1
    fi
    LAST_FAIL=""
fi

# ── 3. Check running containers ─────────────────────────

step 2 7 "Checking running containers"

EXECUTOR_COMPOSE_DIR=""
all_containers=$(docker ps --format "{{.Names}}" 2>/dev/null || true)
has_validator=false has_executor=false has_unknown=false has_backup=false
unknown_list=""

for name in $all_containers; do
    case "$name" in
        pod_*)       ;;  # handled by abort_on_active_rentals below
        filler_*)    ;;  # Lium's Default Job: kept through setup, see filler_list below
        lium-storage-*) has_backup=true ;;  # a renter's backup or restore; it can run on after the rental ends
        container_*|lium_storage_check_*) has_validator=true ;;  # a validator's scrape or its vloopback test
        executor-*|executor_*)
            has_executor=true
            # the runner's own containers carry a path inside the runner: keep looking for one that exists on the host
            if [ ! -f "$EXECUTOR_COMPOSE_DIR/docker-compose.yml" ]; then
                EXECUTOR_COMPOSE_DIR=$(docker inspect "$name" --format '{{ index .Config.Labels "com.docker.compose.project.working_dir" }}' 2>/dev/null || true)
            fi
            ;;
        *)           has_unknown=true; unknown_list="$unknown_list\n    - $name" ;;
    esac
done

abort_on_active_rentals

if [ "$has_validator" = true ]; then
    fail "Validator check in progress (container_* or lium_storage_check_* containers). Wait ~30 seconds and retry."
    exit 1
fi

if [ "$has_backup" = true ]; then
    fail "A renter's backup or restore is running (lium-storage-* container). Do not stop it: that loses the backup."
    fail "Run this script again when this prints nothing: docker ps -q --filter name=lium-storage-"
    exit 1
fi

if [ "$has_unknown" = true ]; then
    fail "Unknown containers found — stop them manually before proceeding:"
    echo -e "$unknown_list"
    exit 1
fi

find_executor_compose() {
    # 1. Label from container
    [ -n "$EXECUTOR_COMPOSE_DIR" ] && [ -f "$EXECUTOR_COMPOSE_DIR/docker-compose.yml" ] && return 0
    # 2. Current directory
    [ -f ./docker-compose.yml ] && EXECUTOR_COMPOSE_DIR="$(pwd)" && return 0
    # 3. Known paths
    for d in \
        "$HOME/compute-subnet/neurons/executor" \
        /root/compute-subnet/neurons/executor \
        /home/*/compute-subnet/neurons/executor \
        "$HOME/executor" \
        /root/executor; do
        [ -f "$d/docker-compose.yml" ] && EXECUTOR_COMPOSE_DIR="$d" && return 0
    done
    return 1
}

if [ "$has_executor" = true ]; then
    find_executor_compose || EXECUTOR_COMPOSE_DIR=""
    warn "Executor containers will be stopped and restarted after setup."
    if [ -n "$EXECUTOR_COMPOSE_DIR" ] && [ -f "$EXECUTOR_COMPOSE_DIR/docker-compose.yml" ]; then
        EXECUTOR_STOPPED_DIR="$EXECUTOR_COMPOSE_DIR"
        docker compose -f "$EXECUTOR_COMPOSE_DIR/docker-compose.yml" down 2>/dev/null \
            || { fail "Failed to stop executor. Run 'docker compose down' manually from: $EXECUTOR_COMPOSE_DIR"; exit 1; }
        ok "Executor stopped via compose ($EXECUTOR_COMPOSE_DIR)."
        if [ "$UNATTENDED_UPGRADE" = true ]; then
            # compose leaves the containers the runner started; while they run a rental could still start
            EXECUTOR_STOPPED_IDS=$(docker ps -q --filter "name=executor") \
                || { fail "Docker did not list the executor's containers. Nothing was changed."; exit 1; }
            # shellcheck disable=SC2086  # one id per word
            [ -z "$EXECUTOR_STOPPED_IDS" ] || docker stop $EXECUTOR_STOPPED_IDS >/dev/null \
                || { fail "The executor's containers did not stop. Nothing was changed."; exit 1; }
        fi
    elif [ "$UNATTENDED_UPGRADE" = true ]; then
        fail "Executor compose file not found: unattended, the executor could not be started again. Nothing was changed."
        exit 1
    else
        # Compose file missing — stop and remove executor containers directly
        executor_ids=$(docker ps --filter "name=executor" -q 2>/dev/null || true)
        if [ -n "$executor_ids" ]; then
            # shellcheck disable=SC2086  # one id per word
            docker stop $executor_ids > /dev/null 2>&1
            # shellcheck disable=SC2086
            docker rm $executor_ids > /dev/null 2>&1
        fi
        ok "Executor containers stopped (compose file not found — restart manually after setup)."
        EXECUTOR_COMPOSE_DIR=""  # Clear so we don't try to restart
    fi
fi

if [ "$UNATTENDED_UPGRADE" = true ]; then
    # the validator came in through the executor, so a listing without one was a failed listing: with the executor
    # still up a rental could start under the Docker restart
    [ -n "$EXECUTOR_STOPPED_DIR" ] || { fail "No running executor was listed. Nothing was changed."; exit 1; }
    # the executor is down, so no rental can start from here on; one that started since the check above, or a Docker
    # that cannot say, ends the run before Docker is touched
    late_pods=$(docker ps -a --filter "name=pod_" --format '{{.Names}}') \
        || { fail "Docker did not list its containers. Nothing was changed."; exit 1; }
    [ -z "$late_pods" ] || { fail "A rental started. Nothing was changed."; exit 1; }
    ! engy_default_job_runs || { fail "A Default Job of Engy runs. Nothing was changed."; exit 1; }
    # from here this run may change Docker's configuration: cleanup puts this copy back if Docker does not return
    DAEMON_JSON_BACKUP="$(dirname "$UPGRADE_ATTEMPT_FILE")/daemon.json.before-upgrade"
    cp "$(host_path /etc/docker/daemon.json)" "$DAEMON_JSON_BACKUP" 2>/dev/null || : > "$DAEMON_JSON_BACKUP"
fi

# every Default Job, also one already stopped (by hand or an earlier run): all are kept and started after setup
filler_list=$(docker ps -a --format '{{.Names}}' 2>/dev/null | awk '/^filler_/ {printf "%s ", $1}' || true)
if [ -n "$filler_list" ]; then
    warn "Lium's Default Job will be stopped and started again after setup (do not remove it)."
    # shellcheck disable=SC2086  # one name per word
    docker stop $filler_list > /dev/null 2>&1 || true
fi

# Stopped containers are left alone: they are the provider's own, Docker restarts fine with them (the stopped
# Default Job above proves it), and removing them deleted unrelated user containers
ok "Docker is clear for sysbox installation."

# ── 4. Install ──────────────────────────────────────────

step 3 7 "Installing packages"

ensure_nvidia_container_toolkit_repo || exit 1
# a broken repository of the provider's own, or another apt that reads the lists now, does not stop the install below
apt_install update -qq || { LAST_FAIL=""; warn "Went on with the package lists apt could read."; }
# fuse3 before the .deb: its postinst starts sysbox-fs, which needs fusermount3 (see check_fuse3)
if ! apt_install install -y -qq nvidia-container-toolkit jq fuse3; then
    ! apt_locked || exit 1   # a second try would wait another 5 minutes with the executor down
    # the docs tell providers to hold nvidia-*, and apt refuses to upgrade a held package
    apt_install install -y -qq --no-upgrade nvidia-container-toolkit jq fuse3 || exit 1
    LAST_FAIL=""
    warn "Kept the installed versions of these packages."
fi
ok "nvidia-container-toolkit, jq, fuse3"
allow_sysboxfs_in_fusermount3_apparmor || exit 1

if [ "$SKIP_INSTALL" = false ]; then
    LOCAL_DEB="./${SYSBOX_DEB_NAME}"
    if [ -f "$LOCAL_DEB" ]; then
        SYSBOX_DEB="$LOCAL_DEB"
    else
        SYSBOX_DEB=$(mktemp /tmp/sysbox-ce.XXXXXX.deb)
        DOWNLOADED_DEB="$SYSBOX_DEB"
        ok "Downloading sysbox v${SYSBOX_VERSION}..."
        # wget's own limits are 20 tries without a connect timeout: a blocked address would wait 20 minutes in silence
        wget -nv --timeout=30 --tries=3 -O "$SYSBOX_DEB" "$SYSBOX_DEB_URL" \
            || { fail "Could not download Sysbox: $SYSBOX_DEB_URL (GitHub sends the file from release-assets.githubusercontent.com). Open outgoing port 443 to both, then run this again."; exit 1; }
        actual=$(sha256sum "$SYSBOX_DEB" | cut -d' ' -f1)
        [ "$actual" = "$SYSBOX_SHA" ] || { fail "Checksum mismatch!"; exit 1; }
    fi
    SYSBOX_CTL=$(mktemp -d)
    dpkg-deb -e "$SYSBOX_DEB" "$SYSBOX_CTL"
    seed_sysbox_network_config "$(sed -n 's/^bip_subnet="\(.*\)"$/\1/p' "$SYSBOX_CTL/postinst")" \
        "$(sed -n 's/^pool_subnet="\(.*\)"$/\1/p' "$SYSBOX_CTL/postinst")" || { rm -rf "$SYSBOX_CTL"; exit 1; }
    rm -rf "$SYSBOX_CTL"
    apt_install install -y -qq "$SYSBOX_DEB" || exit 1
    ok "Sysbox v${SYSBOX_VERSION} installed."
else
    ok "Sysbox already installed, skipping."
fi
install_sysbox_restart_dropins || exit 1

# ── 5. Configure Docker ────────────────────────────────

step 4 7 "Configuring Docker"

CONFIG='{"runtimes":{"sysbox-runc":{"path":"/usr/bin/sysbox-runc"},"nvidia":{"path":"nvidia-container-runtime","runtimeArgs":[]}},"features":{"cdi":false}}'

# Docker >= 29.5 gives containers a private time namespace and puts it in the OCI spec; sysbox-runc
# does not know that namespace type and rejects the whole spec. Set only on daemons that know the
# flag — an unknown feature key on an older daemon is untested and would cost us the restart below.
if docker_version_ge 29 5; then
    CONFIG=$(echo "$CONFIG" | jq -c '.features["time-namespaces"] = false')
    ok "Docker >= 29.5: disabling time namespaces for sysbox."
fi

if data_root_should_hold_the_images; then
    CONFIG=$(echo "$CONFIG" | jq -c '.features["containerd-snapshotter"] = false')
    ok "Docker's images go to its own disk, not to the system disk."
fi

mkdir -p /etc/docker
if [ -f /etc/docker/daemon.json ]; then
    cp /etc/docker/daemon.json /etc/docker/daemon.json.bak
    jq --argjson p "$CONFIG" '. * $p' /etc/docker/daemon.json > /tmp/daemon.json.tmp \
        || { fail "Failed to merge daemon.json (invalid JSON?). Backup: daemon.json.bak"; exit 1; }
    [ -s /tmp/daemon.json.tmp ] || { fail "Merged daemon.json is empty. Backup: daemon.json.bak"; exit 1; }
    mv /tmp/daemon.json.tmp /etc/docker/daemon.json
    ok "Merged into daemon.json (backup: daemon.json.bak)."
else
    echo "$CONFIG" | jq . > /etc/docker/daemon.json
    ok "Created daemon.json."
fi

if docker_version_ge 29 2; then
    rm -f /var/run/cdi/nvidia.yaml /etc/cdi/nvidia.yaml
    systemctl disable --now nvidia-cdi-refresh.path nvidia-cdi-refresh.service 2>/dev/null || true
    ok "Cleaned up CDI specs (Docker >= 29.2)."
fi

# ── 6. Restart Docker ──────────────────────────────────

step 5 7 "Restarting Docker"

systemctl restart docker
for _ in $(seq 1 30); do docker ps &>/dev/null && break; sleep 1; done
docker ps &>/dev/null || { fail "Docker failed to restart. Check: journalctl -u docker.service"; exit 1; }
ok "Docker is running."
if [ -n "$filler_list" ]; then
    # shellcheck disable=SC2086  # one name per word
    if docker start $filler_list > /dev/null 2>&1; then
        ok "Lium's Default Job started again."
    else
        warn "Lium's Default Job did not start again; the validator starts a new one on its next check."
    fi
fi

# ── 7. Verify ──────────────────────────────────────────

step 6 7 "Verifying sysbox + GPU and a size-limited volume"

if VERIFY_OUT=$(docker run --rm --runtime=sysbox-runc --gpus all "$VERIFY_IMAGE" nvidia-smi 2>&1); then
    ok "A GPU container starts under sysbox-runc."
    VLOOPBACK_OK=true
    setup_vloopback || VLOOPBACK_OK=false
    if [ "$VLOOPBACK_OK" = true ]; then
        echo ""
        echo -e "  ${G}╔══════════════════════════════════════════╗${N}"
        echo -e "  ${G}║  SUCCESS: Sysbox is working with GPUs!   ║${N}"
        echo -e "  ${G}╚══════════════════════════════════════════╝${N}"
        echo ""
        ok "Your executor now supports Docker-in-Docker."
        preflight_reminder
    fi

    # ── 8. Restart executor ──────────────────────────────
    # also after a vloopback failure: the node was running before and still earns without disk limits
    if [ -n "$EXECUTOR_COMPOSE_DIR" ]; then
        step 7 7 "Restarting executor"
        if docker compose -f "$EXECUTOR_COMPOSE_DIR/docker-compose.yml" up -d 2>/dev/null; then
            ok "Executor restarted ($EXECUTOR_COMPOSE_DIR)."
        else
            warn "Failed to restart executor. Run manually: cd $EXECUTOR_COMPOSE_DIR && docker compose up -d"
        fi
    fi
    if [ "$VLOOPBACK_OK" = false ]; then
        fail_vloopback
        exit 1
    fi
else
    echo ""
    fail "Verification FAILED. The test container said:"
    # the docker run error names the cause (e.g. no CDI device driver); ticket-0478 had only "FAILED"
    printf '%s\n' "$VERIFY_OUT" | tail -n 20 | sed 's/^/    /'
    echo ""
    fail "Diagnostics:"
    echo ""
    failure_diagnostics
    echo ""
    time_namespace_hint "$VERIFY_OUT"
    fail "Check: journalctl -u docker.service --no-pager -n 20"
    fail "Check: journalctl -u sysbox-mgr.service --no-pager -n 20"
    exit 1
fi
