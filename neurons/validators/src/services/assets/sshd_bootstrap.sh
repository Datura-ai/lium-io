#!/bin/sh
# Rental-container SSH bootstrap (DAH-2341: race-safe against images that
# start sshd themselves).
#
# The container image's own entrypoint may generate host keys and start sshd
# concurrently with this script (e.g. runpod-style /start.sh). This script
# therefore never assumes it owns sshd bring-up; it converges on an invariant
# instead: "host keys exist and sshd is listening on :22". Who got there
# first does not matter.
#
# Decision flow:
#   1. sshd already running          -> converge (no keygen), verify, exit.
#   2. sshd binary present           -> wait up to a grace period for the
#      image to start sshd itself; if it appears -> converge, verify, exit.
#   3. fallback: install sshd if missing, then (under a lock shared with
#      lium images' /start.sh) generate missing host keys, harden config,
#      start sshd. A failed start is re-checked: if sshd is running anyway
#      (lost a benign start race), that is success.
#   4. verify: sshd running AND listening on port 22 — the exit code of this
#      script reflects the invariant, not individual command exit codes.
#
# Callers treat a non-zero exit as bootstrap failure (fatal for templates
# with ships_sshd=True), so exit 1 only when sshd is genuinely not serving.
set -eu

# LIUM_* environment overrides exist for tests (which cannot write /run or
# /root) and for operational tuning; production execs never set them.
RUN_DIR="${LIUM_RUN_DIR:-/run}"
SSH_DIR="${LIUM_SSH_DIR:-/root/.ssh}"
SSHD_CONFIG="${LIUM_SSHD_CONFIG:-/etc/ssh/sshd_config}"
PASSWD_FILE="${LIUM_PASSWD_FILE:-/etc/passwd}"
PRIVSEP_DIR="${LIUM_PRIVSEP_DIR:-/var/empty}"
# --static-dir DIR names the pinned static OpenSSH the validator copied into the container. With it, an
# image without sshd gets that build and no package manager runs; without it, the image's package manager installs sshd.
STATIC_DIR=""

WATCHDOG_PIDFILE="$RUN_DIR/sshd-watchdog.pid"
WATCHDOG_LOG="/tmp/sshd-watchdog.log"
SLEEP_SECONDS=30
SCRIPT_PATH="$0"

# Non-negative integer (capped) or the fallback — the timing knobs feed
# `[ -lt/-ge ]` tests that would abort the script under `set -eu` on malformed
# input, and `docker exec` inherits the image's ENV, so a hostile image must
# not be able to stretch the wait loops via oversized LIUM_* values.
int_or() {
    case "${1:-}" in
        *[!0-9]* | "")
            printf '%s' "$2"
            return 0
            ;;
    esac
    if [ "$1" -gt "$3" ]; then
        printf '%s' "$3"
    else
        printf '%s' "$1"
    fi
}

# Shared with lium images' /start.sh setup_ssh — keep the path in sync.
LOCK_DIR="$RUN_DIR/lium-ssh-setup.lock"
LOCK_TIMEOUT_SECS="$(int_or "${LIUM_SSH_LOCK_TIMEOUT_SECS:-}" 60 300)"
LOCK_HELD=0

# Grace period to let a self-starting image bring sshd up before the fallback
# takes over. Resolved in main: --grace flag > LIUM_SSHD_GRACE_SECS > default
# (only applies when an sshd binary ships in the image — an image without
# sshd cannot self-start it, so waiting would be pure latency).
DEFAULT_GRACE_SECS="$(int_or "${LIUM_SSHD_GRACE_SECS:-}" 10 300)"
VERIFY_TIMEOUT_SECS="$(int_or "${LIUM_SSHD_VERIFY_SECS:-}" 15 120)"

CONFIG_CHANGED=0

log() {
    printf '%s\n' "$1"
}

is_sshd_running() {
    if command -v pgrep >/dev/null 2>&1; then
        if pgrep -x sshd >/dev/null 2>&1; then
            return 0
        fi
    fi

    if command -v ps >/dev/null 2>&1; then
        if ps -ef 2>/dev/null | grep '[s]shd' >/dev/null 2>&1; then
            return 0
        fi

        if ps 2>/dev/null | grep '[s]shd' >/dev/null 2>&1; then
            return 0
        fi
        return 1
    fi

    # no pgrep and no ps (a slim image on the static sshd, which brings no procps): read /proc
    command -v pgrep >/dev/null 2>&1 && return 1
    for comm in "${LIUM_PROC_DIR:-/proc}"/[0-9]*/comm; do
        if [ "$(cat "$comm" 2>/dev/null)" = sshd ]; then
            return 0
        fi
    done
    return 1
}

# A listener on :22 (hex 0016) in LISTEN state (0A). The remote address of a
# listening socket is all zeroes, which keeps established/outbound rows with
# port 22 on the far side from matching.
is_sshd_listening() {
    checked=0
    # Intentionally unquoted: space-separated list of files.
    for tcp_file in ${LIUM_PROC_TCP_FILES:-/proc/net/tcp /proc/net/tcp6}; do
        [ -r "$tcp_file" ] || continue
        checked=1
        if grep -E ':0016 0+:0+ 0A ' "$tcp_file" >/dev/null 2>&1; then
            return 0
        fi
    done

    # No readable /proc/net/tcp* — cannot observe sockets; do not fail the
    # bootstrap on missing observability alone.
    if [ "$checked" -eq 0 ]; then
        return 0
    fi

    return 1
}

get_sshd_binary() {
    # Exclusive override (absolute path) — when set, the standard locations
    # are not consulted at all, so tests fully control binary presence.
    if [ -n "${LIUM_SSHD_BIN:-}" ]; then
        if [ -x "$LIUM_SSHD_BIN" ]; then
            printf '%s\n' "$LIUM_SSHD_BIN"
            return 0
        fi
        return 1
    fi

    if [ -x /usr/sbin/sshd ]; then
        printf '%s\n' "/usr/sbin/sshd"
        return 0
    fi

    if command -v sshd >/dev/null 2>&1; then
        command -v sshd
        return 0
    fi

    return 1
}

APT_ETC="${LIUM_APT_ETC:-/etc/apt}"
APT_PACKAGES="openssh-server ncurses-term xauth python3 wget ca-certificates"
# the tools the package-installed sshd used to bring along, which the pinned build does not
EXTRA_APT_PACKAGES="python3 wget ca-certificates openssh-client"
EXTRAS_LOG="${LIUM_EXTRAS_LOG:-/tmp/lium-extras.log}"
EXTRAS_DONE="$RUN_DIR/lium-extras.done"
EXTRAS_PIDFILE="$RUN_DIR/lium-extras.pid"
# the watchdog re-runs an unfinished install every 10th pass (5 min), until a mirror serves it
EXTRAS_EVERY_PASSES=10

# The image's apt sources narrowed to the distro's `main` component, which holds every package
# installed here; flat third-party repos (the CUDA one) drop out. A full `apt-get update` reads
# ~36 MB of indexes (universe, CUDA) and took 2-8 min on slow node links before the install
# began (DAH-6029). Prints the temp dir, or fails when nothing is left to read.
apt_main_only_dir() {
    command -v mktemp >/dev/null 2>&1 || return 1
    dir="$(mktemp -d)" || return 1
    mkdir -p "$dir/parts"
    for f in "$APT_ETC/sources.list" "$APT_ETC"/sources.list.d/*.list; do
        [ -f "$f" ] || continue
        sed -n -E 's/^[[:space:]]*(deb[[:space:]]+(\[[^]]*\][[:space:]]+)?[^[:space:]]+[[:space:]]+[^[:space:]]+)[[:space:]](.*[[:space:]])?main([[:space:]].*)?$/\1 main/p' "$f"
    done > "$dir/sources.list"
    for f in "$APT_ETC"/sources.list.d/*.sources; do
        [ -f "$f" ] || continue
        # deb822: keep binary stanzas that list main, narrowed to it ([ \t] since old mawk lacks classes)
        awk 'BEGIN { RS = ""; ORS = "" }
        {
            n = split($0, lines, "\n"); out = ""; field = ""; comps = ""; types = ""
            for (i = 1; i <= n; i++) {
                l = lines[i]
                # multi-line values: a continuation line starts with a blank and belongs to the field above, comments between them too
                if (l ~ /^[ \t]/) {
                    if (field == "components") { comps = comps " " l; continue }
                    if (field == "types") { types = types " " l; continue }
                } else if (l ~ /^[A-Za-z][A-Za-z0-9-]*:/) {
                    field = tolower(substr(l, 1, index(l, ":") - 1))  # field names are case-insensitive
                    if (field == "components") { comps = substr(l, 12); out = out "Components: main\n"; continue }
                    if (field == "types") { types = substr(l, 7); out = out "Types: deb\n"; continue }
                } else if (l !~ /^#/) {
                    field = ""
                }
                out = out l "\n"
            }
            if (comps ~ /(^|[ \t])main([ \t]|$)/ && types ~ /(^|[ \t])deb([ \t]|$)/) print out "\n"
        }' "$f" > "$dir/parts/$(basename "$f")"
    done
    if [ -s "$dir/sources.list" ] || [ -n "$(cat "$dir"/parts/* 2>/dev/null)" ]; then
        printf '%s\n' "$dir"
        return 0
    fi
    rm -rf "$dir"
    return 1
}

# The image's own start-up can be running apt-get when this script starts (DAH-6029: lock held
# by the container's early apt-get). Wait that out instead of failing into the slow all-sources
# fallback; any other apt failure returns at once.
APT_LOCK_WAIT_TRIES="$(int_or "${LIUM_APT_LOCK_WAIT_TRIES:-}" 36 120)"
apt_get() {
    tries=0
    while :; do
        if apt-get "$@" 2>"$RUN_DIR/lium-apt.err"; then
            cat "$RUN_DIR/lium-apt.err" >&2
            return 0
        fi
        cat "$RUN_DIR/lium-apt.err" >&2
        if ! grep -q 'Could not get lock' "$RUN_DIR/lium-apt.err" || [ "$tries" -ge "$APT_LOCK_WAIT_TRIES" ]; then
            return 1
        fi
        tries=$((tries + 1))
        sleep 5
    done
}

# A failed index fetch (Ubuntu's "Mirror sync in progress?", a dead backports mirror) leaves the
# other lists usable: install from them when only -updates or -backports failed. The base suite
# and -security (the pocket that carries openssh's security fixes) must have arrived. Both E:
# (bad index) and W: (unreachable InRelease) failures count. Reads the last apt_get's stderr.
apt_lists_usable() {
    # any other fatal line (an unsigned or 403'd repository) makes apt stop summarising later fetches
    if grep '^E: ' "$RUN_DIR/lium-apt.err" | grep -qv -e '^E: Failed to fetch ' -e '^E: Some index files failed to download'; then
        return 1
    fi
    failed="$(sed -n 's|^[EW]: Failed to fetch .*/dists/\([^/ ]*\)/.*|\1|p' "$RUN_DIR/lium-apt.err" | sort -u)"
    [ -n "$failed" ] || return 1
    for suite in $failed; do
        case "$suite" in
            *-backports | *-updates) ;;
            *) return 1 ;;
        esac
    done
    log "Some package lists failed to download; installing from the rest"
}

# One apt user at a time in the pod: run_jupyter.sh takes this lock too, so neither fails on the
# other's dpkg lock nor installs from package lists the other's `update` just narrowed to main.
# shortcut: an image without flock (util-linux) runs unlocked as before; add a mkdir lock if one turns up
apt_install() {
    if ! command -v flock >/dev/null 2>&1; then
        apt_install_unlocked "$@"
        return
    fi
    (
        if ! flock -w $((APT_LOCK_WAIT_TRIES * 5)) 9; then
            log "Another apt install in the pod still holds $RUN_DIR/lium-apt.lock; not installing"
            exit 1
        fi
        apt_install_unlocked "$@"
    ) 9>> "$RUN_DIR/lium-apt.lock"
}

# apt-get install of the given packages from the main package lists, else from all of the image's sources
apt_install_unlocked() {
    export DEBIAN_FRONTEND=noninteractive
    if main_dir="$(apt_main_only_dir)"; then
        apt_main="-o Dir::Etc::SourceList=$main_dir/sources.list -o Dir::Etc::SourceParts=$main_dir/parts"
        # shellcheck disable=SC2086 # $apt_main is a word list
        if { apt_get update $apt_main || apt_lists_usable; } && apt_get install -y --no-install-recommends "$@" $apt_main; then
            rm -rf "$main_dir"
            return 0
        fi
        rm -rf "$main_dir"
        log "Install from the main package lists failed; retrying with all of the image's apt sources"
    fi
    apt_get update && apt_get install -y --no-install-recommends "$@"
}

install_sshd() {
    if command -v apt-get >/dev/null 2>&1; then
        # shellcheck disable=SC2086 # APT_PACKAGES is a word list
        apt_install $APT_PACKAGES
        return 0
    fi

    if command -v apk >/dev/null 2>&1; then
        apk add --no-cache openssh
        return 0
    fi

    if command -v dnf >/dev/null 2>&1; then
        dnf install -y openssh-server
        return 0
    fi

    if command -v yum >/dev/null 2>&1; then
        yum install -y openssh-server
        return 0
    fi

    log "No supported package manager found to install sshd"
    return 1
}

# every file of static_sshd.FILES: sshd execs sshd-session and sshd-auth per login, the config names sftp-server.
# Each must match the stamp the validator writes last, so an older build or a mix of two left by a failed copy
# never starts.
static_sshd_ready() {
    [ -n "$STATIC_DIR" ] || return 1
    for f in sshd sshd-session sshd-auth sftp-server ssh-keygen; do
        [ -x "$STATIC_DIR/$f" ] || return 1
    done
    [ -f "$STATIC_DIR/SHA256SUMS" ] || return 1
    (cd "$STATIC_DIR" && sha256sum -c SHA256SUMS) >/dev/null 2>&1
}

# The image has no sshd and the validator gave the pinned build: no package manager runs, whatever the image's
# mirrors are doing
uses_static_sshd() {
    ! get_sshd_binary >/dev/null 2>&1 && static_sshd_ready
}

ensure_sshd_installed() {
    if get_sshd_binary >/dev/null 2>&1; then
        return 0
    fi

    if [ -n "$STATIC_DIR" ]; then
        if static_sshd_ready; then
            return 0
        fi
        log "The pinned sshd is missing from $STATIC_DIR or does not match its SHA256SUMS"
        return 1
    fi

    install_sshd

    if get_sshd_binary >/dev/null 2>&1; then
        return 0
    fi

    log "sshd binary is unavailable after installation attempt"
    return 1
}

acquire_lock() {
    waited=0
    while ! mkdir "$LOCK_DIR" 2>/dev/null; do
        if [ "$waited" -ge "$LOCK_TIMEOUT_SECS" ]; then
            log "SSH setup lock busy for ${LOCK_TIMEOUT_SECS}s; proceeding without it"
            return 0
        fi
        sleep 1
        waited=$((waited + 1))
    done
    LOCK_HELD=1
    # Never leak the lock, whatever exit path `set -eu` takes.
    trap release_lock EXIT
}

release_lock() {
    if [ "$LOCK_HELD" -eq 1 ]; then
        rmdir "$LOCK_DIR" 2>/dev/null || true
        LOCK_HELD=0
    fi
}

# The text of sshd_config and of every file it includes, each once. A relative Include starts in sshd_config's folder.
# shortcut: misses a file name with a space and a value given as `sshd -o`; read `sshd -T` if an image needs either
sshd_config_text() {
    seen="|"
    set -- "$SSHD_CONFIG"
    while [ $# -gt 0 ]; do
        case "$seen" in *"|$1|"*) shift; continue ;; esac
        seen="$seen$1|"
        cat "$1" 2>/dev/null && echo
        # shellcheck disable=SC2046 # a list of globs
        set -- "$@" $(sed -n 's/^[[:space:]]*Include[[:space:]=]\{1,\}\([^#]*\).*/\1/Ip' "$1" 2>/dev/null |
            tr -s '" \t' '\n' | sed "s|^[^/]|${SSHD_CONFIG%/*}/&|")
        shift
    done
}

# Port 22 is public: by default sshd drops logins at random once ten scanner connections are open, and keeps each 120 s.
# A value the image sets itself, in any file sshd reads, stays: of two MaxStartups lines sshd may take the last, ours.
# Neither option is allowed inside a Match block.
limit_sshd_logins() {
    [ -f "$SSHD_CONFIG" ] || return 0
    for limit in "LoginGraceTime 30" "MaxStartups 60:30:200"; do
        if sshd_config_text | grep -iE "^[[:space:]]*${limit%% *}[[:space:]=]" >/dev/null; then continue; fi
        match_line="$(grep -niE '^[[:space:]]*Match[[:space:]]' "$SSHD_CONFIG" | head -n 1 | cut -d: -f1)"
        if [ -n "$match_line" ]; then
            sed -i "${match_line}i $limit" "$SSHD_CONFIG" 2>/dev/null
        else
            printf '\n%s\n' "$limit" 2>/dev/null >> "$SSHD_CONFIG"
        fi && CONFIG_CHANGED=1 || log "Could not set sshd $limit"
    done
}

harden_sshd_config() {
    limit_sshd_logins
    sshd_config="$SSHD_CONFIG"
    [ -f "$sshd_config" ] || return 0
    if grep -q '^# lium-hardened$' "$sshd_config" 2>/dev/null; then
        return 0
    fi
    # sshd honors the first matching directive — comment out any existing
    # occurrences before appending, otherwise our values would be ignored on
    # base images that ship explicit settings. A read-only /etc/ssh must not
    # abort the whole bootstrap (the exit code belongs to the sshd invariant,
    # not to hardening), so failures here are logged and skipped.
    if ! sed -i -E 's/^[[:space:]]*(PasswordAuthentication|ChallengeResponseAuthentication|KbdInteractiveAuthentication)[[:space:]]+.*/# lium-disabled &/I' "$sshd_config" 2>/dev/null; then
        log "Could not harden sshd config (read-only?); skipping"
        return 0
    fi
    if ! printf '\n# lium-hardened\nPasswordAuthentication no\nKbdInteractiveAuthentication no\nChallengeResponseAuthentication no\n' >> "$sshd_config" 2>/dev/null; then
        log "Could not append hardened sshd config; skipping"
        return 0
    fi
    CONFIG_CHANGED=1
}

# A running sshd only re-reads its config on SIGHUP/restart. When the config
# was hardened after the daemon came up (image-started sshd), nudge the master
# via its pidfile — never pgrep, which would also hit per-session processes.
reload_sshd_if_config_changed() {
    if [ "$CONFIG_CHANGED" -ne 1 ]; then
        return 0
    fi

    for pidfile in "$RUN_DIR/sshd.pid" /var/run/sshd.pid; do
        if [ -f "$pidfile" ]; then
            sshd_pid="$(cat "$pidfile" 2>/dev/null || true)"
            case "${sshd_pid:-}" in
                *[!0-9]* | "") continue ;;
            esac
            # a number left from before a container restart can be a renter's process, which SIGHUP would end
            if grep -qsx sshd "/proc/$sshd_pid/comm" && kill -HUP "$sshd_pid" 2>/dev/null; then
                log "Sent SIGHUP to sshd (pid $sshd_pid) to load hardened config"
                return 0
            fi
        fi
    done

    log "Hardened sshd config but found no sshd pidfile to reload"
}

prepare_ssh_dir() {
    mkdir -p "$RUN_DIR/sshd"
    mkdir -p "$SSH_DIR"
    chmod 700 "$SSH_DIR"
}

# The static build's own config, key-only. Host keys stay in /etc/ssh, where pod_ssh_host_key.sh writes the pod's key.
write_static_sshd_config() {
    cat > "$STATIC_DIR/sshd_config" << EOF
# written by the Lium SSH bootstrap for the pinned static OpenSSH
Port 22
LoginGraceTime 30
MaxStartups 60:30:200
HostKey ${LIUM_SSH_HOST_KEY_DIR:-/etc/ssh}/ssh_host_ed25519_key
HostKey ${LIUM_SSH_HOST_KEY_DIR:-/etc/ssh}/ssh_host_ecdsa_key
HostKey ${LIUM_SSH_HOST_KEY_DIR:-/etc/ssh}/ssh_host_rsa_key
PidFile $RUN_DIR/sshd.pid
PubkeyAuthentication yes
AuthenticationMethods publickey
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitEmptyPasswords no
PermitRootLogin prohibit-password
AuthorizedKeysFile .ssh/authorized_keys
# no PAM in this build: the renter's environment reaches sessions through ~/.ssh/environment (static_sshd.ENVIRONMENT_SCRIPT)
PermitUserEnvironment yes
X11Forwarding no
AllowTcpForwarding yes
Subsystem sftp $STATIC_DIR/sftp-server
LogLevel INFO
EOF
}

# sshd refuses to start without its privilege separation user and an empty root-owned directory
prepare_static_runtime() {
    mkdir -p "$PRIVSEP_DIR" "${LIUM_SSH_HOST_KEY_DIR:-/etc/ssh}"
    chmod 755 "$PRIVSEP_DIR"
    if ! grep -q '^sshd:' "$PASSWD_FILE" 2>/dev/null; then
        uid=74
        while cut -d: -f3 "$PASSWD_FILE" 2>/dev/null | grep -qx "$uid"; do
            uid=$((uid + 1))
        done
        printf 'sshd:x:%s:65534:sshd privilege separation:%s:/bin/false\n' "$uid" "$PRIVSEP_DIR" >> "$PASSWD_FILE"
    fi
    "$STATIC_DIR/ssh-keygen" -A
    write_static_sshd_config
}

prepare_sshd_runtime() {
    prepare_ssh_dir
    if uses_static_sshd; then
        prepare_static_runtime
        return 0
    fi
    ssh-keygen -A
    # sshd does not start without its config: in a pod that lost the file no reboot would bring SSH back. Not while
    # the image installs openssh-server: that writes the config last and would keep ours.
    if [ ! -f "$SSHD_CONFIG" ] && ! grep -qsxE 'apt|apt-get|dpkg' "${LIUM_PROC_DIR:-/proc}"/[0-9]*/comm; then
        printf 'Subsystem sftp internal-sftp\n' > "$SSHD_CONFIG" || true
        # UsePAM is off unless set, and without it pam_env gives SSH sessions none of the renter's /etc/environment
        [ ! -f "${LIUM_PAM_SSHD:-/etc/pam.d/sshd}" ] || printf 'UsePAM yes\n' >> "$SSHD_CONFIG" || true
    fi
    harden_sshd_config
}

# The image's sshd when it has one, else the pinned build with its own config. Absolute path: sshd re-executes
# itself from argv[0] on SIGHUP.
start_sshd() {
    if sshd_bin="$(get_sshd_binary)"; then
        "$sshd_bin"
    else
        "$STATIC_DIR/sshd" -f "$STATIC_DIR/sshd_config"
    fi
}

start_sshd_if_needed() {
    if is_sshd_running; then
        return 0
    fi

    if ! start_sshd; then
        # Lost a benign start race (the image's sshd bound :22 between our
        # check and our start) — only a real failure if sshd is still down.
        if is_sshd_running; then
            log "sshd was started concurrently; continuing"
            return 0
        fi
        return 1
    fi
}

# Adopt an sshd somebody else (image entrypoint, previous bootstrap) started:
# no keygen, just the pieces this script still guarantees — key-injection
# dir, config hardening, and the restart watchdog.
converge_on_running_sshd() {
    prepare_ssh_dir
    harden_sshd_config
    reload_sshd_if_config_changed
    spawn_watchdog
}

# Terminal adopt path: converge, prove the invariant, and exit with it.
adopt_and_finish() {
    log "$1"
    converge_on_running_sshd
    verify_sshd
    exit 0
}

wait_for_image_sshd() {
    grace="$1"
    waited=0
    while [ "$waited" -lt "$grace" ]; do
        if is_sshd_running; then
            return 0
        fi
        sleep 1
        waited=$((waited + 1))
    done
    is_sshd_running
}

verify_sshd() {
    waited=0
    while [ "$waited" -lt "$VERIFY_TIMEOUT_SECS" ]; do
        if is_sshd_running && is_sshd_listening; then
            return 0
        fi
        sleep 1
        waited=$((waited + 1))
    done

    running=no
    listening=no
    if is_sshd_running; then running=yes; fi
    if is_sshd_listening; then listening=yes; fi
    log "sshd verification failed after ${VERIFY_TIMEOUT_SECS}s"
    log "(running=$running, listening=$listening)"
    return 1
}

# The pod heals its own SSH (DAH-6042): every pass checks the bootstrap's invariant, an sshd
# listening on :22, not only an sshd process (a leftover session process is named sshd too).
# `set -e` is off here: one failed step (a log write on a full disk, a keygen error) must not
# end the only thing that brings sshd back.
watchdog_loop() {
    set +e
    passes=0
    while true; do
        # first check one interval in: the bootstrap has just verified sshd, or the image is still starting it
        sleep "$SLEEP_SECONDS"
        if ! is_sshd_running || ! is_sshd_listening; then
            acquire_lock
            if ensure_sshd_installed; then
                prepare_sshd_runtime
                if is_sshd_listening && is_sshd_running; then
                    :
                elif ! start_sshd; then
                    log "Failed to restart sshd from watchdog"
                else
                    log "Watchdog restarted sshd"
                fi
            else
                log "Watchdog could not install sshd"
            fi
            release_lock
        fi
        # the optional tools are part of the pod's invariant too: a mirror that was down at the bootstrap
        # leaves them missing only until it serves again
        if [ $((passes % EXTRAS_EVERY_PASSES)) -eq 0 ] && uses_static_sshd; then
            spawn_extras_install
        fi

        passes=$((passes + 1))
        # tests only: stop after N passes
        [ "$passes" = "${LIUM_WATCHDOG_PASSES:-}" ] && return 0
    done
}

spawn_watchdog() {
    if [ -f "$WATCHDOG_PIDFILE" ]; then
        watchdog_pid="$(cat "$WATCHDOG_PIDFILE" 2>/dev/null || true)"
        # /run outlives a container restart, where the recorded number can be another process's
        if [ -n "${watchdog_pid:-}" ] && grep -qs -e --watchdog-loop "/proc/$watchdog_pid/cmdline"; then
            log "sshd watchdog already running with pid $watchdog_pid"
            return 0
        fi
    fi

    rm -f "$WATCHDOG_PIDFILE"

    # the watchdog restarts the same sshd the bootstrap chose, the pinned build included
    if command -v nohup >/dev/null 2>&1; then
        nohup sh "$SCRIPT_PATH" --watchdog-loop ${STATIC_DIR:+--static-dir "$STATIC_DIR"} >> "$WATCHDOG_LOG" 2>&1 &
    else
        sh "$SCRIPT_PATH" --watchdog-loop ${STATIC_DIR:+--static-dir "$STATIC_DIR"} >> "$WATCHDOG_LOG" 2>&1 &
    fi

    watchdog_pid=$!
    printf '%s\n' "$watchdog_pid" > "$WATCHDOG_PIDFILE"
    log "Started sshd watchdog with pid $watchdog_pid"
}

# Detached, so the exec (and the rent) never waits on the image's mirrors. Once installed, or while one
# install is still running, nothing is spawned.
spawn_extras_install() {
    [ -f "$EXTRAS_DONE" ] && return 0
    extras_pid="$(cat "$EXTRAS_PIDFILE" 2>/dev/null || true)"
    if [ -n "${extras_pid:-}" ] && grep -qs -e --install-extras "/proc/$extras_pid/cmdline"; then
        return 0
    fi
    if command -v nohup >/dev/null 2>&1; then
        nohup sh "$SCRIPT_PATH" --install-extras < /dev/null >> "$EXTRAS_LOG" 2>&1 &
    else
        sh "$SCRIPT_PATH" --install-extras < /dev/null >> "$EXTRAS_LOG" 2>&1 &
    fi
    printf '%s\n' "$!" > "$EXTRAS_PIDFILE"
    log "Installing optional tools in the background (log: $EXTRAS_LOG)"
}

# Never fails the rent: a dead mirror leaves the tools missing until the watchdog's next run of this
if [ "${1:-}" = "--install-extras" ]; then
    set +e
    if ! command -v apt-get >/dev/null 2>&1; then
        log "No apt-get in this image; optional tools not installed"
        : > "$EXTRAS_DONE"
    # shellcheck disable=SC2086 # EXTRA_APT_PACKAGES is a word list
    elif apt_install $EXTRA_APT_PACKAGES; then
        log "Optional tools installed"
        : > "$EXTRAS_DONE"
    else
        log "Optional tools not installed; SSH is unaffected"
    fi
    exit 0
fi

if [ "${1:-}" = "--watchdog-loop" ]; then
    if [ "${2:-}" = "--static-dir" ]; then
        STATIC_DIR="${3:-}"
    fi
    printf '%s\n' "$$" > "$WATCHDOG_PIDFILE"
    watchdog_loop
    exit 0
fi

GRACE_SECS=""
VULKAN_ICD_ONLY=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --grace)
            shift
            GRACE_SECS="${1:-}"
            ;;
        --vulkan-icd-only)
            VULKAN_ICD_ONLY=1
            ;;
        --static-dir)
            shift
            STATIC_DIR="${1:-}"
            ;;
        *)
            log "Ignoring unknown argument: $1"
            ;;
    esac
    shift || break
done
GRACE_SECS="$(int_or "${GRACE_SECS:-}" "" 300)"

# The chosen sshd is kept beside this script, so a re-run with no arguments (the executor's recovery after a pod
# restart) starts the same pinned build, never the image's package manager.
MODE_FILE="${LIUM_SSHD_MODE_FILE:-$SCRIPT_PATH.static-dir}"
if [ -n "$STATIC_DIR" ]; then
    printf '%s\n' "$STATIC_DIR" > "$MODE_FILE" || log "Could not record the pinned sshd dir in $MODE_FILE"
elif [ -f "$MODE_FILE" ]; then
    STATIC_DIR="$(cat "$MODE_FILE" 2>/dev/null || true)"
fi

# Headless Vulkan: the NVIDIA toolkit injects the driver libraries but, on many hosts, no ICD
# file, or only the GLX one, which needs an X server. Register the EGL library, which works
# without one. Best effort: it never fails the bootstrap.
ensure_vulkan_egl_icd() {
    icd_dir="${LIUM_VULKAN_ICD_DIR:-/etc/vulkan/icd.d}"
    egl_dir="${LIUM_EGL_VENDOR_DIR:-/usr/share/glvnd/egl_vendor.d}"
    for lib_dir in ${LIUM_NVIDIA_LIB_DIRS:-/usr/lib/x86_64-linux-gnu /usr/lib64 /usr/lib/aarch64-linux-gnu}; do
        [ -e "$lib_dir/libEGL_nvidia.so.0" ] || continue
        # the same for OpenGL without a display: without this file it runs on the CPU (Mesa llvmpipe)
        if ! grep -qs libEGL_nvidia "$egl_dir"/*.json /etc/glvnd/egl_vendor.d/*.json; then
            mkdir -p "$egl_dir" &&
                printf '%s\n' '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' \
                    > "$egl_dir/10_nvidia.json" &&
                log "Registered the NVIDIA EGL OpenGL driver"
        fi
        if grep -qs libEGL_nvidia "$icd_dir"/*.json /usr/share/vulkan/icd.d/*.json; then
            return 0
        fi
        mkdir -p "$icd_dir" &&
            printf '%s\n' '{"file_format_version":"1.0.1","ICD":{"library_path":"libEGL_nvidia.so.0","api_version":"1.3"}}' \
                > "$icd_dir/nvidia_egl_icd.json" &&
            log "Registered the NVIDIA EGL Vulkan driver"
        return 0
    done
}
ensure_vulkan_egl_icd || true
# an image that starts its own sshd (docker_service: image_manages_services) gets the ICD step, the login limits and
# the watchdog: its start-up script starts sshd once and nothing brings it back (DAH-6042)
if [ -n "${VULKAN_ICD_ONLY:-}" ]; then
    limit_sshd_logins
    reload_sshd_if_config_changed
    spawn_watchdog
    exit 0
fi

# 1. Somebody already brought sshd up (image entrypoint won outright, or this
#    is a re-run) — adopt it, never touch host keys.
if is_sshd_running; then
    adopt_and_finish "sshd already running; adopting existing daemon"
fi

# 2. The image ships an sshd binary, so its entrypoint may be about to start
#    it (possibly delayed behind dockerd/pre-start work). Give it a grace
#    period before the fallback claims ownership — this is what removes the
#    concurrent-keygen window against images we do not control.
if get_sshd_binary >/dev/null 2>&1; then
    if [ -z "${GRACE_SECS:-}" ]; then
        GRACE_SECS="$DEFAULT_GRACE_SECS"
    fi
    if [ "$GRACE_SECS" -gt 0 ]; then
        log "Waiting up to ${GRACE_SECS}s for image-provided sshd"
        if wait_for_image_sshd "$GRACE_SECS"; then
            adopt_and_finish "Image-provided sshd came up; adopting it"
        fi
        log "No image-provided sshd after ${GRACE_SECS}s; falling back to own bring-up"
    fi
fi

# 3. Fallback: this script owns sshd bring-up. The lock is taken before the install: a
#    second run of this script (the validator retries the exec once after a dropped SSH
#    transport) must wait out the first run's `apt-get install`, not trip on its dpkg lock.
acquire_lock
ensure_sshd_installed
if is_sshd_running; then
    # The image's setup slipped in while we were installing/locking.
    release_lock
    adopt_and_finish "sshd appeared before fallback bring-up; adopting it"
fi
prepare_sshd_runtime
if ! start_sshd_if_needed; then
    log "Fallback sshd start failed"
fi
# start_sshd_if_needed may have *adopted* an sshd that appeared concurrently
# (either before its running-check or by losing the bind race) — that daemon
# loaded the pre-hardening config, so nudge it like the converge path does.
# No-op when the config did not change; redundant-but-harmless SIGHUP when
# the daemon we just started already read the hardened config.
reload_sshd_if_config_changed
release_lock
spawn_watchdog

# 4. The exit code reflects the invariant, not who did what.
verify_sshd

# 5. The pinned sshd is up: python3, wget, CA certs and the ssh client come from the image's mirrors in the
#    background; they never delay or fail the bootstrap. Readiness means SSH, not these tools: waiting
#    for them would put the mirrors back on the rent path (static_sshd/README.md, "Readiness means SSH").
if uses_static_sshd; then
    spawn_extras_install
fi
