"""DAH-7320: a fixed-size disk for a Volume's s3fs cache, so the cache never takes disk the node sold to pods.

Mounted into the plugin instance's rootfs before `docker plugin enable`; the plugin's own s3fs wrapper
(s3fs_volume_plugin/s3fs) turns the cache on only when it finds the disk. Best effort: without the disk the Volume
works as before, only without a cache.

Nothing to clean up: the backing file is unlinked once attached, and the loop and crypt devices close with the mount,
so the kernel frees the space when Docker drops the plugin's mounts (disable, rm) or the node goes down. The key exists
only in kernel memory, so the renter's files are unreadable after that.
"""

import shlex

CACHE_DISK_GB = 20
# left free on the node beside the cache disk (the fresh sizing's headroom)
KEEP_FREE_GB = 10
TIMEOUT_SECONDS = 60

# $1: docker root, $2: plugin id, $3: the host's uptime in seconds from which no disk is taken any more
_HOST_SCRIPT = f"""
R="$1/plugins/$2/rootfs"; C="$R/var/cache/s3fs"; I="$R/var/cache/s3fs.img"; L=
D="lium-s3fs-$(printf %.12s "$2")"
fail() {{
    umount "$C"; cryptsetup close "$D"; [ -z "$L" ] || losetup -d "$L"; rm -f "$I"
    echo "s3fs_cache_skipped $1"; exit 0
}}
mountpoint -q "$C" && {{ echo s3fs_cache_ready; exit 0; }}
trap 'fail timeout' TERM
[ -x "$R/usr/local/bin/s3fs" ] || fail plugin_without_cache_support
# A node without cryptsetup runs the plugin image's copy, with that image's own loader and libraries. Such a node may
# lack the device-mapper udev rules too, and waiting for them never ends, so that copy makes the device node itself.
command -v cryptsetup >/dev/null || cryptsetup() {{
    DM_DISABLE_UDEV=1 "$R"/usr/lib/*-linux-gnu/ld-linux-*.so.* --library-path "$(echo "$R"/usr/lib/*-linux-gnu)" "$R/usr/sbin/cryptsetup" "$@"
}}
cryptsetup --version >/dev/null || fail no_cryptsetup
free_kb=$(df -Pk "$R" | awk 'NR==2 {{print $4}}')
[ "${{free_kb:-0}}" -ge {(CACHE_DISK_GB + KEEP_FREE_GB) * 1024**2} ] || fail no_space
[ "$(cut -d. -f1 /proc/uptime)" -lt "$3" ] || fail late
mkdir -p "$C" && fallocate -l {CACHE_DISK_GB}G "$I" || fail allocate
L=$(losetup -f --show "$I") || fail loop
rm -f "$I"
cryptsetup -q open --type plain --cipher aes-xts-plain64 --key-size 512 --key-file /dev/urandom "$L" "$D" || fail crypt
mkfs.ext4 -q -m 0 -O ^has_journal "/dev/mapper/$D" || fail mkfs
mount -t ext4 -o nodev,nosuid,noatime "/dev/mapper/$D" "$C" || fail mount
cryptsetup close --deferred "$D" >/dev/null; losetup -d "$L"
echo s3fs_cache_ready
"""


def cache_disk_command(plugin_alias: str, *, before_uptime: int) -> str:
    """Prints s3fs_cache_ready or `s3fs_cache_skipped <reason>`. Run it between the instance's disable and enable.
    From `before_uptime` (/proc/uptime, seconds) on it takes no disk: the node's next pod may have sized its own."""
    command = (
        "root=$(/usr/bin/docker info --format '{{.DockerRootDir}}') && "
        "id=$(/usr/bin/docker plugin inspect --format '{{.Id}}' \"$1\") && "
        # -i: cryptsetup waits for the host's udev on a semaphore of the host's IPC namespace
        'exec nsenter -t 1 -m -i -- sh -c "$2" sh "$root" "$id" "$3"'
    )
    # the Docker reads too, so the whole command ends in time
    return (
        f"timeout -k 10 {TIMEOUT_SECONDS} sh -c {shlex.quote(command)} sh {shlex.quote(plugin_alias)} "
        f"{shlex.quote(_HOST_SCRIPT)} {before_uptime} 2>/dev/null || echo s3fs_cache_skipped command_failed"
    )
