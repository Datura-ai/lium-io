"""Squash a renter's image into one layer on the node, for Sysbox nodes that cannot start it as is.

Sysbox 0.7.1 on Docker's classic overlay2 store (and 0.6.6 and older on the containerd store) cannot
ID-map the relative layer paths Docker uses once an image has more layers than fit in one page of
overlay mount options (nestybox/sysbox#725, fixed upstream but not in a Sysbox release yet). A
one-layer copy of the same files starts. The disk check measures Docker's data root, so on the
containerd store (which writes images under containerd's root) it runs only when both share one
filesystem. `docker export | docker import`
keeps only the root filesystem, so the image config is put back with `--change`; SHELL (written into a
shell-form health check instead) and ONBUILD (build-time only) are not carried over.
"""

import json
import math
import re
import shlex
import tomllib
from dataclasses import dataclass

import asyncssh
from core.docker_utils import ALPINE_HELPER_IMAGE, df_command, parse_df_available_bytes

FLATTENED_IMAGE_REPO = "lium-flattened"
# headroom left on the Docker disk after the copy, so the pod and the node still have room to write
FLATTEN_DISK_MARGIN_BYTES = 10 * 1024**3
# what a full-node create may write between its sizing and the flatten's disk check (its container, its volumes):
# the sizing keeps it free beside the copy, as the grant's GiB floors alone leave the check almost none
FLATTEN_SIZING_SLACK_BYTES = 10 * 1024**3
# a 24 GB image takes about 5-15 minutes to copy; past this the create fails with the original error
FLATTEN_TIMEOUT_SECONDS = 1800
_DOCKER_READ_TIMEOUT_SECONDS = 120
FLATTEN_LOCK_PATH = "/root/app/lium-flatten.lock"  # held by a flatten from its disk check to its tag
# touched under the node lock by every disk-measuring create as it measures: a flatten that saw no
# other create before this changed refuses, as that create's grant is not on the node yet
FLATTEN_SIZED_PATH = "/root/app/lium-flatten-sized"
# short lock over "mark a copy as in use" and "remove copies not in use", so a removal never races a reuse
FLATTEN_USE_LOCK_PATH = "/root/app/lium-flatten-use.lock"
# One lease file `<copy id>.<rental lease>` per rental between its flatten (or reuse) and the end of its
# create; a leased copy is never removed. The rental releases it when the create ends (success, failure or
# cancel), after which a container using the copy protects it; the expiry only covers a validator crash.
# Beside the validator's other node state, not on /tmp, which a renter's or provider's files can fill
# (the lock and mark files above too).
FLATTEN_LEASE_DIR = "/root/app/flatten-leases"
FLATTEN_LEASE_EXIT = 93
# the lease is written before the copy, so it covers the copy (bounded by the timeout) and the create after it
FLATTEN_LEASE_MINUTES = FLATTEN_TIMEOUT_SECONDS // 60 + 60
# rentals waiting with a new copy per node: more would let one renter hold that many abandoned copies
FLATTEN_MAX_LEASES = 2
FLATTEN_BUSY_EXIT = 92
FLATTEN_NO_DISK_EXIT = 95
FLATTEN_MEASURE_FAILED_EXIT = 90
# flatten_wait: flock's wait for the node flatten lock ran out, so a copy is still running
FLATTEN_LOCK_TIMEOUT_EXIT = 96

FLATTEN_NO_DISK_RENTER_SENTENCE = (
    "not enough free disk on this node to prepare this image; choose another node or a smaller image"
)


IMAGE_VOLUME_PATH_RENTER_SENTENCE = (
    "this image declares a VOLUME path that is not a plain absolute path "
    "(letters, digits and . _ @ + - / only, no '..'); fix the image's VOLUME and try again"
)
_IMAGE_VOLUME_PATH_RE = re.compile(r"/[A-Za-z0-9._@+/-]*")


class ImageFlattenRefused(RuntimeError):
    """The single-layer copy is refused; the create fails with `renter_sentence`."""

    def __init__(self, renter_sentence: str):
        super().__init__(renter_sentence)
        self.renter_sentence = renter_sentence


class ImageFlattenNoDisk(ImageFlattenRefused):
    def __init__(self, renter_sentence: str = FLATTEN_NO_DISK_RENTER_SENTENCE, short_bytes: int | None = None):
        super().__init__(renter_sentence)
        self.short_bytes = short_bytes


def image_volume_paths(config: dict) -> list[str]:
    """The image's VOLUME paths, sorted; refused unless each is a plain absolute path."""
    paths = sorted(config.get("Volumes") or ())
    for path in paths:
        if not _IMAGE_VOLUME_PATH_RE.fullmatch(path) or ".." in path:
            raise ImageFlattenRefused(IMAGE_VOLUME_PATH_RENTER_SENTENCE)
    return paths


def flatten_no_disk_sentence(short_bytes: int) -> str:
    """The refusal with the measured shortfall. Only nodes whose storage needs the one-layer copy say it, and a node
    that needs no copy can run the image, so that is the route named; disk size is not (the pod disk grows with it)."""
    gb = -(-short_bytes // 1024**3)
    return (
        f"not enough free disk on this node to prepare this image beside this pod's disk ({gb} GB short): "
        "this node must first copy an image with this many layers into a single layer; "
        "rent another node, which may run the image without that copy, or use an image with fewer layers"
    )


class FlattenMeasureFailed(RuntimeError):
    """Only the disk measure failed, after the node lock was held and the mark written."""


class FlattenLockTimedOut(RuntimeError):
    """An image copy held the node flatten lock for the whole wait: the node is busy, not failing."""


class FlattenSizeUnreadable(RuntimeError):
    """A many-layer image's size on disk could not be read, so the room its flatten needs is unknown."""


def _dockerfile_word(value: str) -> str:
    # inside double quotes the Dockerfile parser unescapes only \, " and $ (no variable expansion)
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$") + '"'


def _healthcheck_change(check: dict, shell: list[str]) -> str:
    test = check.get("Test") or []
    if test[:1] == ["NONE"]:
        return "HEALTHCHECK NONE"
    options = "".join(
        f"--{flag}={check[key]}ns "  # inspect gives nanoseconds; 0 means Docker's default
        for flag, key in (
            ("interval", "Interval"),
            ("timeout", "Timeout"),
            ("start-period", "StartPeriod"),
            ("start-interval", "StartInterval"),
        )
        if check.get(key)
    )
    if check.get("Retries"):
        options += f"--retries={check['Retries']} "
    if test[:1] == ["CMD-SHELL"] and len(test) == 2:
        # Docker runs CMD-SHELL through the image's SHELL, which import cannot restore: spell the shell out
        return f"HEALTHCHECK {options}CMD {json.dumps([*shell, test[1]])}"
    if test[:1] == ["CMD"] and len(test) > 1:
        return f"HEALTHCHECK {options}CMD {json.dumps(test[1:])}"
    # one --change is one Dockerfile line; a health check that differs would change how the pod is judged
    raise ValueError(f"health check {test[:1]} cannot be carried over")


def image_flatten_changes(config: dict) -> list[str]:
    """`docker import --change` lines that restore what the flatten drops from the image `Config`."""
    changes: list[str] = []
    # ENTRYPOINT first: in Dockerfile order it clears a CMD set before it
    if config.get("Entrypoint"):
        changes.append(f"ENTRYPOINT {json.dumps(config['Entrypoint'])}")
    if config.get("Cmd"):
        changes.append(f"CMD {json.dumps(config['Cmd'])}")
    for entry in config.get("Env") or ():
        key, _, value = entry.partition("=")
        if "\n" in value or "\r" in value:
            # one --change is one Dockerfile line; dropping the variable would change the program
            raise ValueError(f"environment variable {key} has a line break; cannot carry it over")
        changes.append(f"ENV {key}={_dockerfile_word(value)}")
    if config.get("WorkingDir"):
        changes.append(f"WORKDIR {_dockerfile_word(config['WorkingDir'])}")
    if config.get("User"):
        changes.append(f"USER {_dockerfile_word(config['User'])}")
    for port in sorted(config.get("ExposedPorts") or ()):
        changes.append(f"EXPOSE {port}")
    if volumes := image_volume_paths(config):
        changes.append(f"VOLUME {json.dumps(volumes)}")
    if config.get("StopSignal"):
        changes.append(f"STOPSIGNAL {config['StopSignal']}")
    if config.get("Healthcheck"):
        changes.append(_healthcheck_change(config["Healthcheck"], config.get("Shell") or ["/bin/sh", "-c"]))
    for key, value in sorted((config.get("Labels") or {}).items()):
        if "\n" in key + value or "\r" in key + value:
            continue  # metadata only (e.g. a long description); nothing at run time reads it
        changes.append(f"LABEL {_dockerfile_word(key)}={_dockerfile_word(value)}")
    return changes


def _lease_path(tag: str, lease: str) -> str:
    return f"{FLATTEN_LEASE_DIR}/{shlex.quote(tag.partition(':')[2] + '.' + lease)}"


def _lease_command(tag: str, lease: str) -> str:
    """Mark `tag` as wanted by the rental `lease` until its create ends."""
    return f"mkdir -p {FLATTEN_LEASE_DIR} && touch {_lease_path(tag, lease)}"


def flatten_lease_release_command(lease: str) -> str:
    """Drop the rental's lease: from here a container using the copy, or nothing, keeps it."""
    return f"rm -f {FLATTEN_LEASE_DIR}/*.{shlex.quote(lease)}"


def _reuse_command(tag: str, lease: str) -> str:
    """Exit 0 and lease the copy when it exists; under the use lock so a cleanup cannot remove it in between.
    A copy whose lease cannot be written is not handed out: nothing would stop a cleanup removing it."""
    return (
        f"exec 8>>{FLATTEN_USE_LOCK_PATH}; flock -w {_DOCKER_READ_TIMEOUT_SECONDS} 8 || exit 96; "
        f"/usr/bin/docker image inspect {shlex.quote(tag)} >/dev/null 2>&1 && {_lease_command(tag, lease)}"
    )


def _flatten_command(
    image_id: str,
    tag: str,
    changes: list[str],
    volumes: list[str],
    need_bytes: int,
    lease: str,
    sized_mark: str = "",
    export_factor: int = 0,
    fixed_bytes: int = 0,
) -> str:
    """Under a node-wide lock: reuse a copy another flatten finished meanwhile, refuse a new copy while
    FLATTEN_MAX_LEASES other rentals still wait on theirs, remove every earlier copy
    no container uses and no rental leased in the last FLATTEN_LEASE_MINUTES (so renters cannot fill the
    disk with copies, and a rental never loses its copy before its create), check the Docker disk
    holds `need_bytes` and no create sized its disk since `sized_mark` (flatten_sized_mark_command), create (never start) a container from the image ID, pipe its export into an
    import, tag the result only when both sides succeeded, and always remove the container and its
    volumes. With `export_factor`, a counting export first refuses when the disk cannot also hold
    `export_factor` times the bytes the export really produces plus `fixed_bytes`: Size counts allocated
    blocks, so a sparse file can report far less than the export and the import write. The count and the copy
    share one FLATTEN_TIMEOUT_SECONDS deadline, the bound the lock waiters allow for. Plain sh: no pipefail."""
    t = FLATTEN_TIMEOUT_SECONDS
    change_args = " ".join(f"--change {shlex.quote(c)}" for c in changes)
    # an empty volume per VOLUME path: create would otherwise copy the image's files there (extra disk)
    mounts = " ".join(f"--mount {shlex.quote(f'type=volume,dst={v},volume-nocopy')}" for v in volumes)
    root = "\"$(/usr/bin/docker info --format '{{.DockerRootDir}}')\""
    return (
        # one flatten per node: concurrent rentals would each pass the disk check and copy at once
        f"exec 9>>{FLATTEN_LOCK_PATH}; flock -w {t} 9 || exit 96; "
        f"({_reuse_command(tag, lease)}) && exit 0; "
        f'[ "$(stat -c %y {FLATTEN_SIZED_PATH} 2>/dev/null)" = {shlex.quote(sized_mark)} ] || '
        f"{{ echo 'flatten refused: another create sized its disk meanwhile' >&2; exit {FLATTEN_NO_DISK_EXIT}; }}; "
        f"exec 8>>{FLATTEN_USE_LOCK_PATH}; flock -w {_DOCKER_READ_TIMEOUT_SECONDS} 8 || exit 96; "
        # unknown lease count (unreadable dir) is treated as full: never more waiting copies than the cap
        f"mkdir -p {FLATTEN_LEASE_DIR}; "
        f"held=$(find {FLATTEN_LEASE_DIR} -maxdepth 1 -type f ! -mmin +{FLATTEN_LEASE_MINUTES}) && "
        f'[ "$(printf %s "$held" | grep -c .)" -lt {FLATTEN_MAX_LEASES} ] || '
        f"{{ echo 'flatten refused: other rentals on this node still wait for their copies' >&2; exit {FLATTEN_BUSY_EXIT}; }}; "
        # leased before the copy: a disk that fills during the copy cannot leave the copy unleased
        f"{_lease_command(tag, lease)} || {{ echo 'flatten failed: cannot write the lease' >&2; exit {FLATTEN_LEASE_EXIT}; }}; "
        # any doubt about a lease keeps the copy: an unlistable lease dir skips the cleanup, a lease find
        # cannot read keeps its copy; rmi without -f refuses a copy a container (running or stopped) uses
        f"if ls {FLATTEN_LEASE_DIR} >/dev/null 2>&1 && [ -x {FLATTEN_LEASE_DIR} ]; then "
        f"for old in $(/usr/bin/docker image ls --format '{{{{.Repository}}}}:{{{{.Tag}}}}' {FLATTENED_IMAGE_REPO}); "
        f'do live=$(find {FLATTEN_LEASE_DIR} -maxdepth 1 -name "${{old#*:}}.*" ! -mmin +{FLATTEN_LEASE_MINUTES}) '
        '&& [ -z "$live" ] && /usr/bin/docker rmi "$old" >/dev/null 2>&1; done; '
        "else echo 'flatten: lease dir unreadable, cleanup skipped' >&2; fi; flock -u 8; "
        f"avail=$({df_command(root)} | awk 'NR==2{{print $4}}'); "
        'case "$avail" in ""|*[!0-9]*) echo "flatten failed: unexpected df output" >&2; exit 94;; esac; '
        f'[ "$avail" -ge {int(need_bytes)} ] || {{ echo "flatten avail=$avail" >&2; exit {FLATTEN_NO_DISK_EXIT}; }}; '
        # the ID, not the tag: a pull may move the tag after inspect and the copy would not match its name
        f"cid=$(/usr/bin/docker create --entrypoint /lium-flatten-noop {mounts} {shlex.quote(image_id)}) || exit 97; "
        f"end=$(( $(date +%s) + {t} )); "
        + (_export_count_check(export_factor, fixed_bytes) if export_factor else "")
        # what the count left of the one deadline (timeout 0 would mean no limit)
        + 'left=$(( end - $(date +%s) )); [ "$left" -gt 0 ] || { /usr/bin/docker rm -fv "$cid" >/dev/null 2>&1; '
        'echo "flatten failed: out of time after counting" >&2; exit 98; }; st=$(mktemp); '
        'iid=$( (timeout "$left" /usr/bin/docker export "$cid"; echo $? > "$st") '
        f'| timeout "$left" /usr/bin/docker import {change_args} -); irc=$?; '
        'erc=$(cat "$st"); rm -f "$st"; /usr/bin/docker rm -fv "$cid" >/dev/null 2>&1; rrc=$?; '
        # a left-over container or volume fails the flatten untagged, so the next rental retries the cleanup
        f'if [ "$irc" = 0 ] && [ "$erc" = 0 ] && [ "$rrc" = 0 ]; then {_lease_command(tag, lease)} 2>/dev/null; /usr/bin/docker tag "$iid" {shlex.quote(tag)}; '
        'else [ -n "$iid" ] && /usr/bin/docker rmi -f "$iid" >/dev/null 2>&1; '
        'echo "flatten failed: export=$erc import=$irc rm=$rrc" >&2; exit 98; fi'
    )


def _export_count_check(factor: int, fixed_bytes: int) -> str:
    """Count the export, stopping one byte past what the free disk allows; refuse (container removed) past it.
    The count stops early, so it never knows the real shortfall: the refusal names none."""
    t = FLATTEN_TIMEOUT_SECONDS
    gone = '/usr/bin/docker rm -fv "$cid" >/dev/null 2>&1'
    return (
        f'cap=$(( (avail - {int(fixed_bytes)}) / {int(factor)} )); st=$(mktemp); '
        f'eb=$( (timeout {t} /usr/bin/docker export "$cid"; echo $? > "$st") | head -c $((cap + 1)) | wc -c); '
        'erc=$(cat "$st"); rm -f "$st"; '
        # a wc output test cannot read refuses too (an arithmetic error would end sh)
        f'[ "$eb" -le "$cap" ] 2>/dev/null || {{ {gone}; '
        f'echo "flatten refused: the export is larger than the free disk allows" >&2; exit {FLATTEN_NO_DISK_EXIT}; }}; '
        f'[ "$erc" = 0 ] || {{ {gone}; echo "flatten failed: counting export=$erc" >&2; exit 98; }}; '
    )


def flatten_sized_mark_command() -> str:
    """Prints the mtime of FLATTEN_SIZED_PATH (empty when absent); `_flatten_command` refuses once it changed."""
    return f"stat -c %y {FLATTEN_SIZED_PATH} 2>/dev/null; true"


def flatten_wait_command() -> str:
    root = "\"$(/usr/bin/docker info --format '{{.DockerRootDir}}')\""
    # under the lock a copy holds for its whole run: no copy is half-written while df measures, and a
    # flatten that has not started copying refuses once it sees the mark (nothing to print without flock)
    return (
        f"command -v flock >/dev/null || exit 0; exec 9>>{FLATTEN_LOCK_PATH}; "
        # -E: only flock's own wait running out exits FLATTEN_LOCK_TIMEOUT_EXIT; any other flock status (a crash, an
        # error, or a host flock returning one of this command's own codes) is the plain lock failure (1), named on stderr
        f"flock -E {FLATTEN_LOCK_TIMEOUT_EXIT} -w {FLATTEN_TIMEOUT_SECONDS + 300} 9 || "
        f'{{ s=$?; [ "$s" -eq {FLATTEN_LOCK_TIMEOUT_EXIT} ] && exit $s; echo "flock failed: exit $s" >&2; exit 1; }}; '
        f"touch {FLATTEN_SIZED_PATH} || exit 1; "
        f"{df_command(root)} || exit {FLATTEN_MEASURE_FAILED_EXIT}"
    )


async def wait_for_node_flatten(ssh_client: asyncssh.SSHClientConnection) -> int | None:
    """The Docker disk's free bytes, measured under the node flatten lock, for a create's sizing.

    A copy holds that lock from its disk check to its tag, so the measure waits for a running copy
    (whose pod may have been deleted meanwhile) and counts every copy written so far; it also marks the
    node as sized under that lock, so a flatten that has not started copying refuses (`sized_mark`).
    A disk probe taken before this, outside the lock, may predate a copy and must not size the create.
    None on a node without flock, which runs no flatten. Raises FlattenMeasureFailed when only the
    measure failed (lock held, mark written); any other error when the lock or the mark was not taken,
    which must stop the create: no other sizing is safe then."""
    result = await ssh_client.run(flatten_wait_command(), check=False, timeout=FLATTEN_TIMEOUT_SECONDS + 420)
    if result.exit_status == FLATTEN_MEASURE_FAILED_EXIT:
        raise FlattenMeasureFailed("measuring the disk under the node flatten lock failed")
    if result.exit_status == FLATTEN_LOCK_TIMEOUT_EXIT:
        raise FlattenLockTimedOut("an image copy on this node held the flatten lock for the whole wait")
    if result.exit_status != 0:
        detail = str(result.stderr or "").strip()[-200:]
        raise RuntimeError(f"waiting for any image copy on this node failed (exit {result.exit_status}) {detail}")
    out = str(result.stdout or "")
    try:
        return parse_df_available_bytes(out) if out.strip() else None
    except Exception as exc:
        raise FlattenMeasureFailed(str(exc)) from exc


# Docker switches to the relative layer paths Sysbox cannot ID-map at ~40 layers on the default data root
# and sooner on a longer one. shortcut: a fixed count; an image under it that still fails meets the flatten's own disk check
FLATTEN_BUDGET_MIN_LAYERS = 30


# Sysbox from this version starts a many-layer image as is on Docker's containerd image store (module docstring)
_SYSBOX_CONTAINERD_STARTS_MANY_LAYERS = (0, 7, 0)
_SYSBOX_RUNC_PATHS = ("/usr/bin/sysbox-runc", "/usr/local/bin/sysbox-runc")
_SYSBOX_VERSION = re.compile(r"^\s*version:\s*(\d+)\.(\d+)\.(\d+)", re.MULTILINE)


def node_image_store_command() -> str:
    """Prints Docker's DriverStatus as JSON on one line, then the host's `sysbox-runc --version`; fails on either."""
    # shortcut: the first sysbox-runc on the usual paths, not the one Docker's runtime entry points at; a node where
    # they differ and the image still fails gets the flatten after the failed start, as before
    version = f'for c in {" ".join(_SYSBOX_RUNC_PATHS)}; do [ -x "$c" ] && exec "$c" --version; done; exit 127'
    return (
        "/usr/bin/docker info --format '{{json .DriverStatus}}' && "
        f"{HOST_NSENTER}sh -c {shlex.quote(version)}"
    )


async def node_starts_many_layers(ssh_client: asyncssh.SSHClientConnection) -> bool:
    """True only when the node reads as Docker's containerd image store (its driver-type) with Sysbox at least
    _SYSBOX_CONTAINERD_STARTS_MANY_LAYERS, so it needs no one-layer copy; any read it cannot make or parse is
    False (the copy is kept)."""
    try:
        result = await ssh_client.run(node_image_store_command(), check=True, timeout=_DOCKER_READ_TIMEOUT_SECONDS)
        status_line, _, version_text = str(result.stdout).partition("\n")
        status = dict(json.loads(status_line))
        match = _SYSBOX_VERSION.search(version_text)
    except Exception:
        return False
    return (
        status.get("driver-type") == "io.containerd.snapshotter.v1"
        and match is not None
        and tuple(map(int, match.groups())) >= _SYSBOX_CONTAINERD_STARTS_MANY_LAYERS
    )


def image_copy_bytes(size: int, driver: str) -> int:
    """The disk a new one-layer copy of an image of `size` writes on the storage `driver`, before the margin. On the
    containerd store (any driver but overlay2) the import stores a compressed blob and unpacks a snapshot, so twice
    Size: a snapshots-only image (compressed blobs gone) passes the store checks with Size ~ its unpacked data."""
    return size if driver == "overlay2" else 2 * size


@dataclass
class ImageDiskFacts:
    """What the create read of the pulled image, for the backend to size the next placement of the same image: its
    layer count, and its size on this node's store (None when not read, e.g. a copy already on the node)."""

    layers: int | None = None
    size_bytes: int | None = None


async def flatten_copy_bytes(
    ssh_client: asyncssh.SSHClientConnection, image: str, facts: ImageDiskFacts | None = None
) -> int | None:
    """The disk a one-layer copy of the local `image` would take (`image_copy_bytes` plus FLATTEN_DISK_MARGIN_BYTES), for
    the sizing to keep free; None when the image has too few layers to need one, the node starts it as is
    (`node_starts_many_layers`), its copy is already on the
    node (a flatten reuses it, writing nothing), or it cannot be inspected. Raises FlattenSizeUnreadable when a
    many-layer image's size on disk cannot be read: the copy may be needed, so the sizing must not grant its room.
    `facts` gets the layer count and the size on disk this read finds, whatever it returns or raises."""
    try:
        result = await ssh_client.run(
            "/usr/bin/docker image inspect --format '{{.Size}} {{len .RootFS.Layers}} {{.Id}}' "
            f"{shlex.quote(image)} && /usr/bin/docker info --format '{{{{.Driver}}}}'",
            check=True,
            timeout=_DOCKER_READ_TIMEOUT_SECONDS,
        )
        size_word, layers_word, image_id, driver = str(result.stdout).split()
        size, layers = int(size_word), int(layers_word)
    except Exception:
        return None
    if facts is not None:
        facts.layers = layers
        # on the containerd store the inspect Size of an older Docker leaves out the unpacked snapshots: read below
        facts.size_bytes = size if driver == "overlay2" else None
    if layers < FLATTEN_BUDGET_MIN_LAYERS or await node_starts_many_layers(ssh_client):
        return None
    tag =f"{FLATTENED_IMAGE_REPO}:{image_id.removeprefix('sha256:')}"
    try:
        copy = await ssh_client.run(
            f"/usr/bin/docker image inspect {shlex.quote(tag)} >/dev/null 2>&1",
            check=False,
            timeout=_DOCKER_READ_TIMEOUT_SECONDS,
        )
    except Exception:
        copy = None  # unknown: keep the room for a new copy
    # shortcut: the copy may be removed before the flatten reuses it; the flatten's own disk check then refuses
    if copy is not None and copy.exit_status == 0:
        return None  # reused: no size needed, so an unreadable one does not stop the create
    size = await image_disk_bytes(ssh_client, image_id, size, driver)
    if size is None:
        raise FlattenSizeUnreadable(f"the size on disk of {image!r} on storage driver {driver!r} is unreadable")
    if facts is not None:
        facts.size_bytes = size
    return image_copy_bytes(size, driver) + FLATTEN_DISK_MARGIN_BYTES


_CONTAINERD_DEFAULT_ROOT = "/var/lib/containerd"
_CONTAINERD_NO_CONFIG_EXIT = 3


def containerd_config_command() -> str:
    """Prints /etc/containerd/config.toml on Docker's containerd image store; exits
    _CONTAINERD_NO_CONFIG_EXIT when there is none, any other non-zero when not on that store or unreadable."""
    # a symlink here would resolve inside the helper, not on the node, so it is refused rather than followed
    read = (
        "[ -L /e/containerd ] || [ -L /e/containerd/config.toml ] && exit 1; "
        f"[ -e /e/containerd/config.toml ] || exit {_CONTAINERD_NO_CONFIG_EXIT}; cat /e/containerd/config.toml"
    )
    return (
        "/usr/bin/docker info --format '{{json .DriverStatus}}' | grep -q io.containerd.snapshotter || exit 1; "
        f"/usr/bin/docker run --rm --mount type=bind,src=/etc,dst=/e,readonly {ALPINE_HELPER_IMAGE} "
        f"sh -c {shlex.quote(read)}"
    )


def containerd_root(config: str | None) -> str | None:
    """containerd's root from its config text (None: no config file, so the default root), or None when it
    cannot be told for sure (unparsable, `imports` that may override it, not an absolute path)."""
    if config is None:
        return _CONTAINERD_DEFAULT_ROOT
    try:
        doc = tomllib.loads(config)
    except tomllib.TOMLDecodeError:
        return None
    # shortcut: an imported file may set root too; refuse rather than read the imports
    if doc.get("imports"):
        return None
    # a plugin's own root_path (e.g. the overlayfs snapshotter's) puts its data on a disk this check never reads
    if any(isinstance(p, dict) and p.get("root_path") for p in (doc.get("plugins") or {}).values()):
        return None
    # shortcut: a proxy snapshotter (e.g. stargz) keeps its data under its own process's root; refuse until read
    if doc.get("proxy_plugins"):
        return None
    root = doc.get("root", _CONTAINERD_DEFAULT_ROOT)
    # a comma would split the --mount option the same-disk check binds it with
    if not isinstance(root, str) or not root.startswith("/") or "," in root:
        return None
    return root


def containerd_daemons_command() -> str:
    """List host PID namespace daemons only. The DinD builder runs its own nested containerd."""
    # With --pid=host, NSpid lists one ID for a host process and more for a nested process.
    # Refuse the check if a candidate's namespace depth or arguments cannot be read.
    each = r"""
for p in /proc/[0-9]*; do
    [ "$(cat "$p/comm" 2>/dev/null)" = containerd ] || continue
    depth=$(awk '/^NSpid:/ {print NF - 1}' "$p/status") || exit 1
    [ "$depth" -ge 1 ] || exit 1
    [ "$depth" -eq 1 ] || continue
    tr "\0" " " < "$p/cmdline" || exit 1
    echo
done"""
    return f"/usr/bin/docker run --rm --pid=host {ALPINE_HELPER_IMAGE} sh -c {shlex.quote(each)}"


_CONTAINERD_DEFAULT_ADDRESS = "/run/containerd/containerd.sock"
# where containerd.io and older Docker bundles install ctr
_CTR_PATHS = ("/usr/bin/ctr", "/usr/local/bin/ctr", "/usr/bin/docker-containerd-ctr")
# the executor container has neither ctr nor the containerd socket; it runs privileged with pid: host, so PID 1's
# mount namespace reaches the host's
HOST_NSENTER = "nsenter -t 1 -m -- "


def containerd_address(config: str | None) -> str | None:
    """containerd's socket from its config text (None: no config file, so the default), or None when unreadable."""
    if config is None:
        return _CONTAINERD_DEFAULT_ADDRESS
    try:
        grpc = tomllib.loads(config).get("grpc") or {}
    except tomllib.TOMLDecodeError:
        return None
    address = grpc.get("address") or _CONTAINERD_DEFAULT_ADDRESS if isinstance(grpc, dict) else None
    return address if isinstance(address, str) and address.startswith("/") else None


def managed_containerd_socket_command() -> str:
    """Older Docker info lacks Containerd.Address. Find the host dockerd child's listening socket."""
    script = r"""
dockerd=
for p in /proc/[0-9]*; do
    [ "$(cat "$p/comm" 2>/dev/null)" = dockerd ] || continue
    depth=$(awk '/^NSpid:/ {print NF - 1}' "$p/status") || exit 1
    [ "$depth" -ge 1 ] || exit 1
    [ "$depth" -eq 1 ] || continue
    [ -z "$dockerd" ] || exit 1
    dockerd=${p##*/}
done
[ -n "$dockerd" ] || exit 1
for p in /proc/[0-9]*; do
    [ "$(cat "$p/comm" 2>/dev/null)" = containerd ] || continue
    awk '/^NSpid:/ {host=(NF==2)} END {exit !host}' "$p/status" || continue
    [ "$(awk '/^PPid:/ {print $2}' "$p/status")" = "$dockerd" ] || continue
    for fd in "$p"/fd/*; do
        link=$(readlink "$fd") || continue
        case "$link" in socket:*) echo "$link";; esac
    done | awk 'NR==FNR && FILENAME=="-" {owned[$1]=1; next}
        $4=="00010000" && owned["socket:[" $7 "]"] && $8 ~ /\/containerd\.sock$/ {print $8}' - "$p/net/unix"
done"""
    return f"{HOST_NSENTER}sh -c {shlex.quote(script)}"


def containerd_plugins_command(address: str) -> str:
    """Lists the running daemon's plugins and the roots they export, with the host's ctr on the host's socket
    (exit 127 when the host has no ctr): containerd reads its config only at startup."""
    script = (
        f"for c in {' '.join(_CTR_PATHS)}; do "
        f'[ -x "$c" ] && exec "$c" --address {shlex.quote(address)} plugins ls -d; done; exit 127'
    )
    return f"{HOST_NSENTER}sh -c {shlex.quote(script)}"


def containerd_running_roots(listing: str) -> dict[str, str]:
    """The `root` each plugin of the running containerd exports, keyed `<type>.<id>` (its directory name), from
    `ctr plugins ls -d`."""
    roots: dict[str, str] = {}
    kind = ident = ""
    for words in (line.split() for line in listing.splitlines()):
        if words[:1] == ["Type:"]:
            kind = words[1] if len(words) == 2 else ""
        elif words[:1] == ["ID:"]:
            ident = words[1] if len(words) == 2 else ""
        elif len(words) == 2 and words[0] == "root" and kind and ident:
            roots[f"{kind}.{ident}"] = words[1]
    return roots


def containerd_runs_on_root(listing: str, root: str) -> bool:
    """The running overlayfs snapshotter and content store export exactly their directories under `root`."""
    roots = containerd_running_roots(listing)
    return all(roots.get(d) == f"{root.rstrip('/')}/{d}" for d in _CONTAINERD_DATA_DIRS if "/" not in d)


_CONTAINERD_CONFIG_ARGS = ([], ["--config", "/etc/containerd/config.toml"], ["-c", "/etc/containerd/config.toml"],
                           ["--config=/etc/containerd/config.toml"])


def containerd_daemon_reads_etc_config(daemons: str) -> bool:
    """The host PID namespace has exactly one containerd and it takes its root from /etc/containerd/config.toml: no
    --root, no other --config. A second containerd (e.g. one dockerd started itself) or any other flag
    leaves the daemon serving Docker or its root unknown."""
    lines = [line.split() for line in daemons.splitlines() if line.strip()]
    return len(lines) == 1 and lines[0][1:] in _CONTAINERD_CONFIG_ARGS


# where containerd writes an image's data under its root: the overlayfs snapshots and the content store, and the
# children it writes into (snapshots/, ingest/, blobs/sha256/). Any can be its own mount (or a symlink to one),
# so each is checked, not just the root.
_CONTAINERD_DATA_DIRS = (
    "io.containerd.snapshotter.v1.overlayfs",
    "io.containerd.snapshotter.v1.overlayfs/snapshots",
    "io.containerd.content.v1.content",
    "io.containerd.content.v1.content/ingest",
    "io.containerd.content.v1.content/blobs/sha256",
)


def same_filesystem_as_data_root_command(path: str) -> str:
    """Exit 0 only when `path` and its snapshot and content directories (and the children written into) are on the filesystem of Docker's data
    root, the disk every flatten check measures. Each is its own bind source, which Docker resolves on the node,
    so a symlink counts where it points; a missing path fails the mount and so the check."""
    dirs = [path, *(f"{path.rstrip('/')}/{sub}" for sub in _CONTAINERD_DATA_DIRS)]
    mounts = " ".join(f"--mount {shlex.quote(f'type=bind,src={d},dst=/c{i},readonly')}" for i, d in enumerate(dirs))
    same_fs = " && ".join(f'[ "$(stat -c %d /d/.)" = "$(stat -c %d /c{i}/.)" ]' for i in range(len(dirs)))
    return (
        "root=$(/usr/bin/docker info --format '{{.DockerRootDir}}') || exit 1; "
        f'/usr/bin/docker run --rm --mount "type=bind,src=$root,dst=/d,readonly" {mounts} '
        f"{ALPINE_HELPER_IMAGE} sh -c {shlex.quote(same_fs)}"
    )


# Before Docker 29.8.0 `image inspect` Size on the containerd store leaves out the unpacked snapshots, while
# `image ls` Size counts them (moby/moby#53426: 29.8 gives inspect the list's count)
_CONTAINERD_SIZE_MIN_DOCKER = (29, 8, 0)


def docker_counts_unpacked_size(server_version: str) -> bool:
    """Docker's server version is one whose containerd-store image Size includes the unpacked snapshots."""
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", server_version.strip())
    return bool(match) and tuple(map(int, match.groups())) >= _CONTAINERD_SIZE_MIN_DOCKER


_LISTED_SIZE = re.compile(r"(\d+(?:\.\d+)?(?:e\+\d+)?)(B|kB|MB|GB|TB|PB)")
_LISTED_UNITS = {"B": 1, "kB": 10**3, "MB": 10**6, "GB": 10**9, "TB": 10**12, "PB": 10**15}


def listed_size_bytes(word: str) -> int | None:
    """At least the bytes behind `docker image ls`'s Size word (three significant digits, decimal units: "24.6GB"),
    so a budget from it is never short; None for any other form."""
    match = _LISTED_SIZE.fullmatch(word.strip())
    if not match:
        return None
    # the word is rounded to 3 significant digits: the true size is below 1.005 times it
    return math.ceil(float(match.group(1)) * _LISTED_UNITS[match.group(2)] * 1.005)


async def image_disk_bytes(
    ssh_client: asyncssh.SSHClientConnection, image_id: str, size: int, driver: str
) -> int | None:
    """The bytes the local image `image_id` holds, from its inspect `size`: as is on overlay2 and on a Docker whose
    containerd-store inspect counts the unpacked snapshots; before that (Docker < 29.8) the image list's Size, which
    counts them. None when it cannot be read: the caller refuses rather than budget from the packed size alone."""
    if driver == "overlay2":
        return size
    try:
        version = await ssh_client.run(
            "/usr/bin/docker version --format '{{.Server.Version}}'", check=True, timeout=_DOCKER_READ_TIMEOUT_SECONDS
        )
        if docker_counts_unpacked_size(str(version.stdout)):
            return size
        listed = await ssh_client.run(
            "/usr/bin/docker image ls -a --no-trunc --format '{{.ID}} {{.Size}}'",
            check=True,
            timeout=_DOCKER_READ_TIMEOUT_SECONDS,
        )
    except Exception:
        return None
    words = [line.split() for line in str(listed.stdout).splitlines()]
    sizes = {listed_size_bytes(w[1]) for w in words if len(w) == 2 and w[0] == image_id}
    # one image under several tags lists the same Size; none or a disagreeing or unparsable one is unreadable
    return sizes.pop() if len(sizes) == 1 and None not in sizes else None


async def containerd_store_refusal(ssh_client: asyncssh.SSHClientConnection) -> str | None:
    """None on Docker's containerd image store with containerd's root on the filesystem of Docker's data root; else
    which of those could not be confirmed. Refused whenever either cannot be determined, so a flatten never measures
    the wrong disk (`image_disk_bytes` reads what the image holds on it)."""
    daemons = await ssh_client.run(containerd_daemons_command(), check=False, timeout=_DOCKER_READ_TIMEOUT_SECONDS)
    if daemons.exit_status != 0:
        return "containerd daemon lookup failed"
    if containerd_daemon_reads_etc_config(str(daemons.stdout)):
        read = await ssh_client.run(containerd_config_command(), check=False, timeout=_DOCKER_READ_TIMEOUT_SECONDS)
        if read.exit_status not in (0, _CONTAINERD_NO_CONFIG_EXIT):
            return f"containerd config unreadable (exit {read.exit_status})"
        config = str(read.stdout) if read.exit_status == 0 else None
        root, address = containerd_root(config), containerd_address(config)
        if root is None or address is None:
            return "containerd root or socket not determinable from its config"
    else:
        # Docker can start its own containerd beside the system one. Ask dockerd which socket it uses.
        socket = await ssh_client.run(
            "/usr/bin/docker info --format '{{.Containerd.Address}}'", check=False, timeout=_DOCKER_READ_TIMEOUT_SECONDS
        )
        if socket.exit_status != 0 or str(socket.stdout).strip() in ("", "<no value>"):
            socket = await ssh_client.run(
                managed_containerd_socket_command(), check=False, timeout=_DOCKER_READ_TIMEOUT_SECONDS
            )
        address = str(socket.stdout).strip()
        # A custom exec-root changes the prefix. Never guess between listeners or dial a remote address.
        if socket.exit_status != 0 or not re.fullmatch(r"/[^\s]*containerd\.sock", address):
            return "Docker-managed containerd socket not confirmed"
        root = None
    plugins = await ssh_client.run(
        containerd_plugins_command(address), check=False, timeout=_DOCKER_READ_TIMEOUT_SECONDS
    )
    if root is None:
        # Both live plugins must agree before we measure their actual directories.
        content = containerd_running_roots(str(plugins.stdout)).get("io.containerd.content.v1.content", "")
        root = content.removesuffix("/io.containerd.content.v1.content")
        if not root.startswith("/") or root == content:
            return "running containerd content root unknown"
    if plugins.exit_status != 0 or not containerd_runs_on_root(str(plugins.stdout), root):
        return f"running containerd plugins not under {root} (exit {plugins.exit_status})"
    same = await ssh_client.run(
        same_filesystem_as_data_root_command(root), check=False, timeout=_DOCKER_READ_TIMEOUT_SECONDS
    )
    return None if same.exit_status == 0 else f"containerd root {root} is not on Docker's data-root filesystem"


async def image_store_refusal(ssh_client: asyncssh.SSHClientConnection, driver: str) -> str | None:
    """None when images on storage driver `driver` land on Docker's data-root filesystem, the one a disk check
    measures; else why not. The containerd store reports its snapshotter (e.g. overlayfs) and keeps images outside
    DockerRootDir, so it passes only where containerd_store_refusal confirms its root is on that filesystem."""
    if driver == "overlay2":
        return None
    # only the overlayfs snapshotter's directory is checked; any other snapshotter writes where nothing measures
    return await containerd_store_refusal(ssh_client) if driver == "overlayfs" else "not the overlayfs snapshotter"


async def flatten_image_on_host(
    ssh_client: asyncssh.SSHClientConnection,
    image: str,
    *,
    lease: str,
    reserved_bytes: int = 0,
    sized_mark: str = "",
) -> str:
    """The local tag of a one-layer copy of `image`, built on the node unless one exists already.

    The copy is leased to `lease` (hex, unique per rental): the caller must run
    `flatten_lease_release_command(lease)` on the node once its create ended, however it ended.

    Keyed by the image ID, so a retry or a later rental of the same image reuses the copy. Raises
    ImageFlattenNoDisk when the Docker disk cannot hold the copy and still keep `reserved_bytes`
    (granted to the pod, not yet written) free, or a create sized its disk since `sized_mark` was read
    (flatten_sized_mark_command, before the caller checked for other creates); any other error when it failed or the node does not
    use the classic overlay2 store.
    """
    driver = await ssh_client.run(
        "/usr/bin/docker info --format '{{.Driver}}'", check=True, timeout=_DOCKER_READ_TIMEOUT_SECONDS
    )
    refusal = await image_store_refusal(ssh_client, str(driver.stdout).strip())
    if refusal:
        raise RuntimeError(f"not flattening on storage driver {str(driver.stdout).strip()!r}: {refusal}")
    inspect = await ssh_client.run(
        f"/usr/bin/docker image inspect --format '{{{{json .}}}}' {shlex.quote(image)}",
        check=True,
        timeout=_DOCKER_READ_TIMEOUT_SECONDS,
    )
    info = json.loads(inspect.stdout)
    tag = f"{FLATTENED_IMAGE_REPO}:{info['Id'].removeprefix('sha256:')}"
    existing = await ssh_client.run(
        _reuse_command(tag, lease),
        check=False,
        timeout=_DOCKER_READ_TIMEOUT_SECONDS,
    )
    if existing.exit_status == 0:
        return tag
    config = info.get("Config") or {}
    driver_name = str(driver.stdout).strip()
    fixed = FLATTEN_DISK_MARGIN_BYTES + reserved_bytes
    size = await image_disk_bytes(ssh_client, info["Id"], int(info.get("Size") or 0), driver_name)
    if size is None:
        raise RuntimeError(f"not flattening on storage driver {driver_name!r}: the image's size on disk is unreadable")
    need_bytes = image_copy_bytes(size, driver_name) + fixed
    command = _flatten_command(
        info["Id"],
        tag,
        image_flatten_changes(config),
        image_volume_paths(config),
        need_bytes,
        lease,
        sized_mark,
        # overlay2's Size sums apparent file sizes (sparse files at full length), so only containerd needs the count
        export_factor=0 if driver_name == "overlay2" else 2,
        fixed_bytes=fixed,
    )
    # waits up to one flatten for the node lock, then runs its own
    result = await ssh_client.run(command, check=False, timeout=FLATTEN_TIMEOUT_SECONDS * 3 + 120)
    if result.exit_status == FLATTEN_NO_DISK_EXIT:
        # only the Size check prints avail, against the need computed here; the containerd count names none
        found = re.search(r"flatten avail=(\d+)", str(result.stderr or ""))
        if found and int(found.group(1)) < need_bytes:
            short = need_bytes - int(found.group(1))
            raise ImageFlattenNoDisk(flatten_no_disk_sentence(short), short_bytes=short)
        raise ImageFlattenNoDisk(FLATTEN_NO_DISK_RENTER_SENTENCE)
    if result.exit_status != 0:
        raise RuntimeError(f"flatten exited {result.exit_status}: {str(result.stderr or '')[-2000:]}")
    return tag
