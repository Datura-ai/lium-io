#!/bin/bash
# Limit the host's dirty page cache by the write speed of the Docker-root disk (DAH-7683).
#
# A tenant that writes faster than the disk fills the kernel's write queue in RAM. By default the queue
# can grow to 20 % of RAM (hundreds of GB on a 2-4 TB node), and each container start or removal on the
# node waits until that queue is on disk. Tests on 1-1.5 TB hosts: queue 101-180 GB -> 1.4 GB, Docker
# wait 92-131 s -> 7-13 s. One of two limits, sized by the measured disk speed:
#   per-disk: strict_limit + max_bytes on the Docker-root disk = 2 s of disk speed, 256 MB .. min(2 GB, node / 2).
#             Only on ext4, or on XFS with kernel 6.16+: on Ubuntu 6.8 + XFS it stops writes.
#   node:     vm.dirty_bytes = 10 s of disk speed, 1 GB .. min(10 % of RAM, 32 GB); background = half.
#             Only on XFS with a kernel older than 6.16 (second step of the release), or when the per-disk
#             write fails: it also slows pod volume writes 3x, and Docker does not wait for those
#             (direct-I/O loop volumes).
# Other file systems (btrfs, ZFS) and devices without a writeback setting keep the host setting: on btrfs
# the node limit did not shorten the Docker wait (113 s with and without it).
# A node with a rental on a folder volume is skipped until that rental ends: its saves go to the Docker disk.
# A slow disk (the 256 MB floor applies) that also holds the host's / is skipped: the limit stalls the host's services.
# A lower limit that the provider set is kept. The values reset at reboot; the executor sets them again at start.
# Rollback: lower ALLOWED_GROUP (-1 = no host). At its next start a host out of the release gets its values back.
#
# Fail-open: a failure logs a warning and the host keeps its current setting.

SYS_ROOT=${DIRTY_LIMIT_SYS_ROOT:-}   # test-only prefix for /proc and /sys
VM="$SYS_ROOT/proc/sys/vm"
HOST="$SYS_ROOT/proc/1/root"         # the host's filesystem, seen from this pid-host container
# line 1: the values we wrote ("-" for none): dirty_bytes and the disk's max_ratio_fine. The kernel keeps the disk
# limit as that ratio; max_bytes read back moves with free memory. Line 2: the values before our first write.
# /run is cleared at reboot, as the limits are.
MARK="$HOST/run/lium-dirty-limit"
MB=1000000
# Release in steps: each host is in one of 8 groups by its machine id; groups 0..ALLOWED_GROUP get the limit
# (the same sha256 split as the validator's Sysbox upgrade). -1 = no host, 7 = each host.
ALLOWED_GROUP=${DIRTY_LIMIT_ALLOWED_GROUP:-7}   # the variable is test-only
# 1 = only kernel 6.16+, where the limit removes the Docker wait in full; 2 = the older kernels too.
RELEASE_STEP=${DIRTY_LIMIT_RELEASE_STEP:-1}

log() { echo "[dirty-limit] $*"; }
clamp() { local value=$1 floor=$2 ceiling=$3; [ "$value" -gt "$ceiling" ] && value=$ceiling; [ "$value" -lt "$floor" ] && value=$floor; echo "$value"; }
min() { [ "$1" -lt "$2" ] && echo "$1" || echo "$2"; }

# A host that left the release (ALLOWED_GROUP lowered, or the step moved back) gets back the values it had
# before our first write (line 2 of the mark). A value that changed after our write is the provider's: kept.
remove_ours() {
    local node_ours disk_ours bdi strict max_fine max node background ratio background_ratio
    { read -r node_ours disk_ours; read -r bdi strict max_fine max node background ratio background_ratio; } 2>/dev/null < "$MARK" || return 0
    [ -n "$background_ratio" ] || return 0
    if [ "$(cat "$bdi/max_ratio_fine" 2>/dev/null)" = "$disk_ours" ]; then
        echo "$strict" > "$bdi/strict_limit" && echo "$max_fine" > "$bdi/max_ratio_fine" \
            || { log "cannot remove the per-disk limit; mark kept for the next start"; return 0; }
        log "per-disk limit removed"
    fi
    if [ "$(cat "$VM/dirty_bytes" 2>/dev/null)" = "$node_ours" ]; then
        # the kernel refuses a write of 0 bytes; a ratio write sets the bytes to 0. Each of the two limits has its own unit.
        { if [ "$node" = 0 ]; then echo "$ratio" > "$VM/dirty_ratio"; else echo "$node" > "$VM/dirty_bytes"; fi; } \
            && { if [ "$background" = 0 ]; then echo "$background_ratio" > "$VM/dirty_background_ratio"; else echo "$background" > "$VM/dirty_background_bytes"; fi; } \
            || { log "cannot remove the node limit; mark kept for the next start"; return 0; }
        log "node limit removed"
    fi
    rm -f "$MARK"
}

kernel_at_least_6_16() {
    local major minor
    IFS=.- read -r major minor _ <<< "$1"
    [ "$major" -gt 6 ] || { [ "$major" -eq 6 ] && [ "$minor" -ge 16 ]; }
}

device_of() {
    # major:minor of the filesystem that holds $1 (the kernel's new_encode_dev layout of st_dev)
    local dev
    dev=$(stat -c %d "$1") || return 1
    echo "$(( (dev >> 8) & 0xfff )):$(( (dev & 0xff) | ((dev >> 12) & 0xfff00) ))"
}

bdi_of() {
    # the writeback device of a disk or partition; a partition writes back through its whole disk
    local dir
    dir=$(readlink -f "$SYS_ROOT/sys/dev/block/$1" 2>/dev/null) || return 1
    [ -e "$dir/partition" ] && dir=$(dirname "$dir")
    dir="$SYS_ROOT/sys/class/bdi/$(cat "$dir/dev" 2>/dev/null)"
    [ -w "$dir/strict_limit" ] && [ -w "$dir/max_bytes" ] && [ -w "$dir/max_ratio_fine" ] && echo "$dir"
}

measure_mb_per_s() {
    # 512 MiB written past the page cache onto the Docker-root disk
    local probe="$1/.lium-dirty-limit-probe" start end
    start=$(date +%s%N)
    dd if=/dev/zero of="$probe" bs=1M count=512 oflag=direct 2>/dev/null || { rm -f "$probe"; echo 0; return; }
    end=$(date +%s%N)
    rm -f "$probe"
    echo $(( 512 * 1048576 * 1000 / (end - start) ))
}

host_id=${DIRTY_LIMIT_HOST_ID:-$(cat "$HOST/etc/machine-id" 2>/dev/null)}
[ -n "$host_id" ] || { log "cannot read the machine id; host setting kept"; exit 1; }
group=$(( 0x$(printf %s "$host_id" | sha256sum | cut -c1-8) % 8 ))
if [ "$group" -gt "$ALLOWED_GROUP" ]; then
    log "host group $group is not in the release yet (groups 0..$ALLOWED_GROUP); host setting kept"
    remove_ours
    exit 0
fi
kernel=${DIRTY_LIMIT_KERNEL:-$(uname -r)}
if [ "$RELEASE_STEP" = 1 ] && ! kernel_at_least_6_16 "$kernel"; then
    log "kernel $kernel is older than 6.16: not in the first step of the release; host setting kept"
    remove_ours
    exit 0
fi

# "<driver> <name>" of each volume that a container mounts (a stopped pod starts again); a pod volume is volume_<pod id>,
# and the local driver makes it a folder on the Docker disk
volume_mounts=${DIRTY_LIMIT_VOLUME_MOUNTS-$(set -o pipefail; docker ps -aq | xargs -r docker inspect \
    --format '{{range .Mounts}}{{.Driver}} {{.Name}}{{"\n"}}{{end}}')} \
    || { log "cannot list the volume mounts; host setting kept"; exit 1; }
if grep -q '^local volume_' <<< "$volume_mounts"; then
    log "a rental with a folder volume runs: the limit would slow its saves; host setting kept until the next start"
    remove_ours
    exit 0
fi

node_now=$(cat "$VM/dirty_bytes" 2>/dev/null) && ratio=$(cat "$VM/dirty_ratio" 2>/dev/null) \
    && ram_kb=$(awk '/^MemTotal:/ {print $2}' "$SYS_ROOT/proc/meminfo" 2>/dev/null) && [ -n "$ram_kb" ] \
    || { log "cannot read $VM or meminfo"; exit 1; }
ram_bytes=$((ram_kb * 1024))

docker_root=${DIRTY_LIMIT_DOCKER_ROOT:-$(docker info --format '{{.DockerRootDir}}' 2>/dev/null)}
[ -n "$docker_root" ] || { log "cannot read the Docker root; host setting kept"; exit 1; }
fs=${DIRTY_LIMIT_FS:-$(stat -f -c %T "$HOST$docker_root" 2>/dev/null)}
dev=${DIRTY_LIMIT_DEV:-$(device_of "$HOST$docker_root" 2>/dev/null)}
bdi=$(bdi_of "$dev")
case "$fs" in ext2/ext3|ext4|xfs) ;; *) log "file system $fs: no limit here; host setting kept"; exit 0 ;; esac
[ -n "$bdi" ] || { log "device $dev has no writeback setting: no limit here; host setting kept"; exit 0; }
mb_per_s=${DIRTY_LIMIT_MB_S:-$(measure_mb_per_s "$HOST$docker_root")}
# 25 Dec 2026: with the 256 MB floor on an 82 MB/s disk that also held the host's /, journald and DNS on the host hung
if [ "$((mb_per_s * 2))" -lt 256 ] && [ "$bdi" = "$(bdi_of "${DIRTY_LIMIT_SYSTEM_DEV:-$(device_of "$HOST/" 2>/dev/null)}")" ]; then
    log "the system disk writes only $mb_per_s MB/s: the limit would stall the host's own services; host setting kept"
    remove_ours
    exit 0
fi

node_mb=$(clamp $((mb_per_s * 10)) 1000 "$(min $((ram_bytes / MB / 10)) 32000)")
disk_mb=$(clamp $((mb_per_s * 2)) 256 "$(min 2000 $((node_mb / 2)))")
read -r node_ours disk_ours 2>/dev/null < "$MARK"
before=$(sed -n 2p "$MARK" 2>/dev/null)
[ -n "$before" ] || before="$bdi $(cat "$bdi/strict_limit") $(cat "$bdi/max_ratio_fine") $(cat "$bdi/max_bytes") $node_now $(cat "$VM/dirty_background_bytes") $ratio $(cat "$VM/dirty_background_ratio")"
read -r _ strict_before _ max_before node_before _ <<< "$before"

node_written=${node_ours:--} disk_written=${disk_ours:--}

# per-disk limit: not on XFS with an older kernel (it stops writes there), and not over a stricter one the provider set
disk_target=0
if [ "$fs" != xfs ] || kernel_at_least_6_16 "$kernel"; then
    disk_target=$((disk_mb * MB))
    # never above the limit that the provider had before our first write
    [ "$strict_before" = 1 ] && [ "$max_before" -lt "$disk_target" ] && disk_target=$max_before
    strict_now=$(cat "$bdi/strict_limit") max_now=$(cat "$bdi/max_bytes")
    if [ "$strict_now" = 1 ] && [ "$(cat "$bdi/max_ratio_fine")" != "${disk_ours:-}" ] && [ "$max_now" -le "$disk_target" ]; then
        log "the host's own disk limit ${max_now} B is lower; kept"
        disk_target=$max_now
    elif echo 1 > "$bdi/strict_limit" && echo "$disk_target" > "$bdi/max_bytes"; then
        disk_written=$(cat "$bdi/max_ratio_fine")
    else
        log "write to $bdi failed"
        echo "$strict_now" > "$bdi/strict_limit"
        disk_target=0
    fi
fi

# node limit: only without a per-disk limit; keep the provider's own limit when it is lower
# (dirty_bytes 0 means the ratio of RAM is in force)
node_target=$node_now
if [ "$disk_target" = 0 ]; then
    node_target=$((node_mb * MB))
    [ "$node_before" -gt 0 ] && [ "$node_before" -lt "$node_target" ] && node_target=$node_before
    node_effective=$node_now
    [ "$node_now" -eq 0 ] && node_effective=$((ratio * ram_bytes / 100))
    if [ "$node_now" != "${node_ours:-}" ] && [ "$node_effective" -le "$node_target" ]; then
        log "the host's own node limit ${node_effective} B is lower; kept"
        node_target=$node_now
    elif echo "$node_target" > "$VM/dirty_bytes" && echo $((node_target / 2)) > "$VM/dirty_background_bytes"; then
        node_written=$(cat "$VM/dirty_bytes")
    else
        log "write to $VM failed"
        exit 1
    fi
fi

printf '%s\n%s\n' "$node_written $disk_written" "$before" > "$MARK" 2>/dev/null || log "cannot write $MARK"
log "set fs=$fs kernel=$kernel device=$dev disk_mb_per_s=$mb_per_s dirty_bytes=$node_target disk_max_bytes=$disk_target"
