"""Host device-node discovery for `docker run --device` flags.

Named for NVIDIA because that is why it was written; it now also resolves the RDMA verbs nodes a
rental container needs to use an InfiniBand or RoCE card (DAH-2571).

Why this module exists
----------------------
`docker run --gpus ...` installs a transient device cgroup via the
nvidia-container-runtime hook. On hosts running cgroup v2 with the systemd
cgroup driver, `systemctl daemon-reload` (triggered by routine apt upgrades)
re-evaluates the docker-<id>.scope and overwrites its device program with one
that doesn't know about NVIDIA — `open(/dev/nvidia*)` returns EPERM and NVML
reports "Unknown Error" inside the container. /dev nodes stay visible but
unreadable.

Forwarding the same nodes via explicit `--device /dev/nvidia*` puts them into
HostConfig.Devices, so Docker reapplies the cgroup policy after the scope is
reconfigured. The set of nodes is host-specific (driver version, GPU topology,
MIG, NVSwitch, IMEX) — we probe at runtime instead of hardcoding.

Public surface
--------------
    flags = await build_gpu_flags(ssh_client, gpu_uuids)
        # full ready-to-paste string, e.g.
        # --gpus all --device=/dev/nvidia0 --device=/dev/nvidiactl ...

Failure handling
----------------
`build_gpu_flags` raises only one thing: `MissingRentedGpuError` — a rented UUID the kernel cannot see must not become a
container (DAH-2671, item 1). Every other probe failure (SSH error, missing
nvidia-smi, etc.) is logged at WARNING and the function falls
back to the legacy `--gpus`-only string. The pod still gets created — it
just doesn't get the daemon-reload protection. This trades a known
regression (back to today's behaviour) for resilience against unforeseen
executor-side issues.
"""
from __future__ import annotations

import asyncio
import logging
import re
import shlex
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

import asyncssh
from services.node_host import node_ssh_connect
from services.rental_docker_sdk import GpuDockerConfig, build_gpu_docker_config

from core.utils import _m

if TYPE_CHECKING:
    from services.prerun_host_probe import PrerunHostProbe

logger = logging.getLogger(__name__)

# Distinctive, stable log-message strings so ops can hang a Loki alert on them (DAH-2671, item 1).
# There is no separate alert service in the validator — the structured log line IS the alert.
_KERNEL_GPU_VERDICT_MISSING_MSG = "kernel_gpu_verdict: rented GPU absent from kernel procfs list"
_KERNEL_GPU_VERDICT_DISAGREE_MSG = "kernel_gpu_verdict: kernel procfs vs nvidia-smi XML GPU disagreement"


class MissingRentedGpuError(RuntimeError):
    """A tenant-requested GPU UUID is absent from the kernel (procfs) GPU list.

    The kernel `/proc/driver/nvidia/gpus/*/information` list is the one GPU inventory the NVML
    shim does not author, so this is the truth verdict. Carries the full requested/visible/missing
    UUID lists so the caught event can report counts and both lists without re-parsing the message.
    """

    def __init__(
        self,
        *,
        requested_uuids: Sequence[str],
        visible_uuids: Sequence[str],
        missing_uuids: Sequence[str],
    ):
        self.requested_uuids = list(requested_uuids)
        self.visible_uuids = list(visible_uuids)
        self.missing_uuids = list(missing_uuids)
        super().__init__(
            f"GPU {self.missing_uuids[0]!r} requested by tenant not present on executor; "
            f"visible: {sorted(self.visible_uuids)}"
        )


def _ssh_peer(ssh: asyncssh.SSHClientConnection) -> str | None:
    # host:port of the executor, a usable Loki key even when the caller passes no executor_id
    try:
        peer = ssh.get_extra_info("peername")
    except Exception:
        return None
    if isinstance(peer, tuple | list) and len(peer) >= 2:
        return f"{peer[0]}:{peer[1]}"
    return None


def _emit_missing_rented_gpu(
    ssh: asyncssh.SSHClientConnection,
    exc: MissingRentedGpuError,
    *,
    executor_id: str | None,
    default_extra: dict | None,
) -> None:
    logger.warning(
        _m(
            _KERNEL_GPU_VERDICT_MISSING_MSG,
            {
                **(default_extra or {}),
                "kernel_gpu_verdict": "missing_rented_gpu",
                "executor_id": executor_id,
                "executor_peer": _ssh_peer(ssh),
                "requested_gpu_count": len(exc.requested_uuids),
                "visible_gpu_count": len(exc.visible_uuids),
                "requested_uuids": exc.requested_uuids,
                "visible_uuids": exc.visible_uuids,
                "missing_uuids": exc.missing_uuids,
            },
        )
    )


def _emit_kernel_xml_disagreement(
    ssh: asyncssh.SSHClientConnection,
    gpu_uuids: Sequence[str],
    proc_map: dict[str, int],
    xml_map: dict[str, int],
    *,
    proc_unreadable: bool,
    executor_id: str | None,
    default_extra: dict | None,
) -> None:
    logger.warning(
        _m(
            _KERNEL_GPU_VERDICT_DISAGREE_MSG,
            {
                **(default_extra or {}),
                "kernel_gpu_verdict": "kernel_xml_disagreement",
                "executor_id": executor_id,
                "executor_peer": _ssh_peer(ssh),
                # proc_unreadable distinguishes the honest case (an unreadable /proc map, which
                # enforcement also refuses) from a real spoof (proc readable but missing a card the
                # spoofable XML claims).
                "proc_unreadable": proc_unreadable,
                "enforced": True,
                "requested_uuids": list(gpu_uuids),
                "kernel_visible_uuids": sorted(proc_map),
                "xml_visible_uuids": sorted(xml_map),
                "xml_would_add_uuids": [u for u in gpu_uuids if u not in proc_map and u in xml_map],
            },
        )
    )


# Bound on the per-cycle procfs read in read_kernel_gpu_view (DAH-2662): reading a few procfs files
# is instant on a live host; the same bound CpuTruthCheck puts on its sysfs read.
KERNEL_GPU_UUID_READ_TIMEOUT_SECONDS = 15


def _proc_gpu_info_cmd(root: str = "", *, own_cards: bool = False, with_pci: bool = False) -> str:
    # own_cards (DAH-7076): read `root`'s entry for each card under the container's own
    # /proc/driver/nvidia/gpus (its runtime binds, by PCI bus id), so a host shared by several
    # executors lists only this executor's cards. The bind's name stays when its target is stale.
    loop = (
        f'for d in /proc/driver/nvidia/gpus/*; do f="{root}$d/information"; '
        if own_cards
        else f"for f in {root}/proc/driver/nvidia/gpus/*/information; do "
    )
    fmt, args = ("%s, %s, %s\\n", "uuid, minor, pci") if with_pci else ("%s, %s\\n", "uuid, minor")
    return (
        loop + '[ -r "$f" ] || continue; '
        "awk -F: -v info=\"$f\" '"
        'BEGIN { n = split(info, parts, "/"); pci = parts[n-1] } '
        '$1 == "GPU UUID" { uuid = $2 } '
        '$1 == "Device Minor" { minor = $2 } '
        "END { "
        'gsub(/^[[:space:]]+|[[:space:]]+$/, "", uuid); '
        'gsub(/^[[:space:]]+|[[:space:]]+$/, "", minor); '
        f'if (uuid != "" && minor != "") printf "{fmt}", {args}; '
        "}' \"$f\"; "
        "done 2>/dev/null"
    )


PROC_GPU_INFO_CMD = _proc_gpu_info_cmd()


async def build_gpu_flags(
    ssh_client: asyncssh.SSHClientConnection,
    gpu_uuids: Sequence[str] | None,
    *,
    executor_id: str | None = None,
    default_extra: dict | None = None,
) -> str:
    """Assemble the full GPU flag block for `docker run`.

    Combines two layers:
    - `--gpus` (or `--gpus '"device=<uuid>,..."'` for partial rentals): triggers
      the nvidia-container-runtime hook which bind-mounts userspace libs and the
      `nvidia-smi` binary into the container.
    - `--device /dev/nvidia*`: persists the device cgroup across systemd
      `daemon-reload` and `systemctl restart containerd`. A partial rental
      names its cards by UUID (GPU_LINK_DIR), not by number.

    Falls back to a legacy `--gpus`-only string on any probe failure (logged
    at WARNING). The pod will still be created in the legacy path; it just
    won't survive `systemctl daemon-reload` on the executor host.
    """
    gpu_config = await build_gpu_docker_config_for_executor(
        ssh_client, gpu_uuids, executor_id=executor_id, default_extra=default_extra
    )
    device_flags = _device_flags(
        tuple(device.path_on_host for device in gpu_config.device_mounts)
    )
    return " ".join(flag for flag in (_gpus_flag(gpu_uuids), device_flags) if flag)


async def build_gpu_docker_config_for_executor(
    ssh_client: asyncssh.SSHClientConnection,
    gpu_uuids: Sequence[str] | None,
    *,
    executor_id: str | None = None,
    default_extra: dict | None = None,
    host_probe: PrerunHostProbe | None = None,
    whole_host: bool | None = None,
    rdma: bool = True,
) -> GpuDockerConfig:
    """Resolve structured GPU Docker options for SDK container creation.

    DAH-3257: with ``host_probe`` the kernel minor map, the /dev/nvidiaN list and the shared
    nodes are read from the pre-run probe instead of three SSH commands; the nvidia-smi XML
    fallback and every verdict below are unchanged.
    """
    try:
        if gpu_uuids:
            per_gpu, host_total = await _query_gpu_nodes_for_uuids(
                ssh_client,
                gpu_uuids,
                executor_id=executor_id,
                default_extra=default_extra,
                host_probe=host_probe,
            )
            is_partial_rental = len(per_gpu) < host_total
        else:
            per_gpu = await _query_all_gpu_nodes(ssh_client, host_probe=host_probe)
            is_partial_rental = False
        # The live count alone can be fooled by GPUs that are off the bus at this create. The backend's
        # whole_host=False (protocol 1.18.0) also makes the rental partial, so neither side can grant the devices alone.
        is_partial_rental = is_partial_rental or whole_host is False
        if is_partial_rental and gpu_uuids and await link_gpus(ssh_client):
            per_gpu = tuple(dict.fromkeys(f"{GPU_LINK_DIR}/{uuid}" for uuid in gpu_uuids))

        # On partial rentals (some-but-not-all GPUs on the host), withhold every host-wide node:
        # /dev/nvidia-caps/* are never forwarded (shared_device_nodes_command); the IMEX channel nodes and the RDMA
        # verbs devices belong to the host as a whole, to cards the other tenant may be renting (DAH-2571).
        shared = await _query_shared_nodes(
            ssh_client, is_whole_host_rental=not is_partial_rental, host_probe=host_probe
        )
        if not rdma:
            shared = tuple(node for node in shared if not node.startswith("/dev/infiniband/"))
        return build_gpu_docker_config(gpu_uuids, device_nodes=(*per_gpu, *shared))
    except Exception as exc:
        # 1a: the kernel-truth verdict (a rented UUID absent from procfs) otherwise dies as a bare
        # WARNING. Surface it as a stable structured event so ops can alert on it.
        if isinstance(exc, MissingRentedGpuError):
            _emit_missing_rented_gpu(
                ssh_client, exc, executor_id=executor_id, default_extra=default_extra
            )
            # Fail closed: falling through to the legacy --gpus string would still create the
            # container on a host that cannot hand over a rented card, only without the --device
            # entries. The caller records this create FAILED, the same way gpu_power_cap does.
            raise
        logger.warning(
            _m(
                "nvidia_devices: probe failed, falling back to legacy --gpus only "
                "(pod will not survive systemd daemon-reload on the executor)",
                {"gpu_uuids": list(gpu_uuids) if gpu_uuids else None},
            ),
            exc_info=True,
        )
        return build_gpu_docker_config(gpu_uuids)


def _gpus_flag(gpu_uuids: Sequence[str] | None) -> str:
    if gpu_uuids:
        device_arg = f'"device={",".join(gpu_uuids)}"'
        return f"--gpus {shlex.quote(device_arg)}"
    return "--gpus all"


def _device_flags(nodes: Sequence[str]) -> str:
    return " ".join(f"--device={node}" for node in nodes)


GPU_DEVICE_NODES_CMD = "ls -1d /dev/nvidia[0-9]* 2>/dev/null || true"


async def link_gpus(ssh: asyncssh.SSHClientConnection) -> bool:
    """Point every card's link at its current device node; False (logged) when the host did not take them."""
    try:
        res = await ssh.run(LINK_GPUS_CMD, timeout=KERNEL_GPU_UUID_READ_TIMEOUT_SECONDS)
        error = None if res.exit_status == 0 else f"exit {res.exit_status}: {(res.stderr or '').strip()[:200]}"
    except (asyncssh.Error, OSError) as exc:
        error = repr(exc)
    if error is not None:
        logger.warning(_m("GPU_LINKS_NOT_MADE", {"executor_peer": _ssh_peer(ssh), "error": error}))
    return error is None


def is_missing_gpu_link_error(error_text: str) -> bool:
    return f"{GPU_LINK_DIR}/" in error_text and "no such file or directory" in error_text


async def _query_all_gpu_nodes(
    ssh: asyncssh.SSHClientConnection,
    *,
    host_probe: PrerunHostProbe | None = None,
) -> tuple[str, ...]:
    if host_probe is not None and host_probe.gpu_device_nodes is not None:
        return host_probe.gpu_device_nodes
    res = await ssh.run(GPU_DEVICE_NODES_CMD)
    return _stdout_lines(res.stdout)


async def _query_gpu_nodes_for_uuids(
    ssh: asyncssh.SSHClientConnection,
    gpu_uuids: Sequence[str],
    *,
    executor_id: str | None = None,
    default_extra: dict | None = None,
    host_probe: PrerunHostProbe | None = None,
) -> tuple[tuple[str, ...], int]:
    """Resolve requested UUIDs to /dev/nvidiaN nodes, plus return host GPU count.

    Returns (per_gpu_nodes_in_request_order, host_total_gpu_count). The host
    total lets the caller decide whether this is a partial-host rental.
    """
    errors: list[str] = []
    try:
        uuid_to_minor = await query_gpu_minor_map_from_proc(ssh, host_probe=host_probe)
    except RuntimeError as exc:
        errors.append(str(exc))
        uuid_to_minor = {}
    # An empty map is the real signal, not the exception: HOST_PROC_GPU_INFO_CMD swallows an
    # unreadable procfs (unexpanded glob, `|| continue`, stderr discarded) and exits 0, so an
    # honest host with no readable procfs would otherwise log identically to a spoof.
    proc_unreadable = not uuid_to_minor
    refused_xml_overwrite = False

    if not uuid_to_minor or missing_gpu_uuids(gpu_uuids, uuid_to_minor):
        # The kernel (procfs) map cannot satisfy the request; today we consult the NVML-backed
        # nvidia-smi XML, which the shim can spoof, and let it replace the kernel truth. 1b: treat a
        # kernel-vs-XML disagreement (XML supplies a UUID the kernel lacks) as the finding: refuse
        # the overwrite — the kernel truth stands and the missing-GPU verdict below fires (fail
        # closed).
        try:
            xml_uuid_to_minor = await _query_gpu_minor_map_from_nvidia_smi_xml(ssh)
        except RuntimeError as exc:
            errors.append(str(exc))
            xml_uuid_to_minor = {}

        overwrite_with_xml = bool(xml_uuid_to_minor)
        if xml_uuid_to_minor:
            xml_would_add = [
                u for u in gpu_uuids if u not in uuid_to_minor and u in xml_uuid_to_minor
            ]
            if xml_would_add:
                _emit_kernel_xml_disagreement(
                    ssh,
                    gpu_uuids,
                    uuid_to_minor,
                    xml_uuid_to_minor,
                    proc_unreadable=proc_unreadable,
                    executor_id=executor_id,
                    default_extra=default_extra,
                )
                overwrite_with_xml = False
                refused_xml_overwrite = True
        if overwrite_with_xml:
            uuid_to_minor = xml_uuid_to_minor

    if not uuid_to_minor:
        if refused_xml_overwrite:
            # Enforcement just refused the XML overwrite on an unreadable procfs, so the kernel
            # knows none of the rented cards. A plain RuntimeError here would land in the caller's
            # generic branch and fall back to the legacy --gpus string — the container gets created
            # anyway and fail-closed would not hold. Name the verdict instead.
            raise MissingRentedGpuError(
                requested_uuids=gpu_uuids,
                visible_uuids=[],
                missing_uuids=list(gpu_uuids),
            )
        details = f": {'; '.join(errors)}" if errors else ""
        raise RuntimeError(f"GPU minor discovery returned no UUID/minor rows{details}")

    missing = missing_gpu_uuids(gpu_uuids, uuid_to_minor)
    if missing:
        raise MissingRentedGpuError(
            requested_uuids=gpu_uuids,
            visible_uuids=list(uuid_to_minor),
            missing_uuids=missing,
        )

    # Deduplicated, request order kept: the caller compares this length against the host GPU count
    # to decide whether the rental covers the whole host, so a UUID repeated N times would pass a
    # single-GPU rental off as whole-host and hand it every host-wide device.
    per_gpu = tuple(dict.fromkeys(f"/dev/nvidia{uuid_to_minor[uuid]}" for uuid in gpu_uuids))
    return per_gpu, len(uuid_to_minor)


def missing_gpu_uuids(gpu_uuids: Sequence[str], uuid_to_minor: dict[str, int]) -> list[str]:
    return [uuid for uuid in gpu_uuids if uuid not in uuid_to_minor]


PROC_NVIDIA_PATH = "/proc/driver/nvidia"
PROC_NVIDIA_GPUS_PATH = f"{PROC_NVIDIA_PATH}/gpus"
PROC_GPU_INFO_GLOB = f"{PROC_NVIDIA_GPUS_PATH}/*/information"
# One round-trip: the mounts that sit on /proc/driver/nvidia (raw /proc/self/mountinfo lines), the
# filesystem each information file really lives on (`stat -f %T`: "proc" for procfs), then the
# kernel's UUID list. The evidence comes first so a read through an overlay is recognised before
# its UUIDs are trusted.
KERNEL_GPU_FS_SEPARATOR = "--kernel-gpu-fs--"
KERNEL_GPU_VIEW_SEPARATOR = "--kernel-gpu-uuids--"
# The same files as the host's init process sees them. A container that shares the host's PID
# namespace and is privileged can read them through /proc/1/root; elsewhere that path is the
# container's own root or is not readable.
HOST_PID1_ROOT = "/proc/1/root"
HOST_PID1_MOUNTINFO = "/proc/1/mountinfo"
# DAH-7076: the UUID-to-minor lookup the create step attaches by. The executor's own binds under
# /proc/driver/nvidia/gpus are made when it starts; a GPU reset re-creates the card's host entry and
# the bind keeps pointing at the deleted one until the executor restarts. Through PID 1's root a
# pid:host executor reads the host's entries; where the PID namespace is not shared the same path is
# the container's own view, as before. The container path runs only when that path lists nothing.
HOST_PROC_GPU_INFO_CMD = (
    f"{{ {_proc_gpu_info_cmd(HOST_PID1_ROOT, own_cards=True)}; }} | grep . || {{ {PROC_GPU_INFO_CMD}; }}"
)
# every card of the server, also those of another executor on it
SERVER_GPU_INFO_CMD = f"{{ {_proc_gpu_info_cmd(HOST_PID1_ROOT)}; }} | grep . || {{ {PROC_GPU_INFO_CMD}; }}"
# The driver can number the cards differently at each boot, and Docker looks a device's path up again at every container
# start. A link named by the card's UUID keeps a container on the cards it was created with. The links are in the
# host's /dev, so a boot removes them: Docker refuses the start until link_gpus has made them for the new numbers.
GPU_LINK_DIR = "/dev/lium-gpu"
# fails where PID 1 is not the host's: a link in this container's own /dev is nothing to dockerd
LINK_GPUS_CMD = (
    f"[ ! /proc/1/ns/mnt -ef /proc/self/ns/mnt ] && d={HOST_PID1_ROOT}{GPU_LINK_DIR} && mkdir -p $d && "
    f"m=$({HOST_PROC_GPU_INFO_CMD}) && [ -n \"$m\" ] && echo \"$m\" | tr -d , | "
    '(while read -r uuid minor; do ln -sfn "/dev/nvidia$minor" "$d/$uuid" || exit 1; done)'
)
# the number of the executor's GPU entries, then the host's row for each. Host view only: the container's own binds
# can be stale after a GPU reset (DAH-7076)
COUNTED_HOST_GPU_LIST_CMD = (
    f"ls -1 /proc/driver/nvidia/gpus 2>/dev/null | wc -l; {_proc_gpu_info_cmd(HOST_PID1_ROOT, own_cards=True)}"
)
# the host's whole list follows this executor's own cards in the host view's output
HOST_ALL_CARDS_SEPARATOR = "--host-all-gpu-uuids--"
# then the container's own evidence for its gpus path, whose names pick this executor's cards (r510)
HOST_CONTAINER_MOUNTS_SEPARATOR = "--container-gpu-mounts--"
HOST_CONTAINER_FILES_SEPARATOR = "--container-gpu-files--"


def kernel_gpu_view_cmd(*, host_view: bool = False) -> str:
    root = HOST_PID1_ROOT if host_view else ""
    mountinfo = HOST_PID1_MOUNTINFO if host_view else "/proc/self/mountinfo"
    glob = f"{root}{PROC_GPU_INFO_GLOB}"
    return (
        f"grep -F ' /proc/driver/nvidia' {mountinfo} 2>/dev/null; "
        f"echo {KERNEL_GPU_FS_SEPARATOR}; stat -f -c '%n %T' {glob} 2>/dev/null; "
        f"stat -c '%n|%F' {glob} 2>/dev/null; "
        f"echo {KERNEL_GPU_VIEW_SEPARATOR}; "
        + (
            f"{_proc_gpu_info_cmd(root, own_cards=True, with_pci=True)}; echo {HOST_ALL_CARDS_SEPARATOR}; {_proc_gpu_info_cmd(root, with_pci=True)}; "
            f"echo {HOST_CONTAINER_MOUNTS_SEPARATOR}; grep -F ' /proc/driver/nvidia' /proc/self/mountinfo 2>/dev/null; "
            f"echo {HOST_CONTAINER_FILES_SEPARATOR}; stat -f -c '%n %T' {PROC_GPU_INFO_GLOB} 2>/dev/null; "
            f"stat -c '%n|%F' {PROC_GPU_INFO_GLOB} 2>/dev/null; "
            f'for d in {PROC_NVIDIA_GPUS_PATH}/*; do [ -e "$d" ] && echo "$d/information"; done'
            if host_view
            else _proc_gpu_info_cmd(root, with_pci=True)
        )
    )


KERNEL_GPU_VIEW_CMD = kernel_gpu_view_cmd()
HOST_KERNEL_GPU_VIEW_CMD = kernel_gpu_view_cmd(host_view=True)
# procfs reports size 0 for the card's `information` node, so `stat -c %F` on a real node answers
# "regular empty file"; a file the peer wrote into the runtime's tmpfs answers "regular file".
INFORMATION_FILE_KINDS = ("regular file", "regular empty file")
FOREIGN_MOUNTS_NAMED = 8  # the event names this many; the peer writes mountinfo, so it is capped
_INFORMATION_FILE_RE = re.compile(
    rf"{re.escape(PROC_NVIDIA_GPUS_PATH)}/[0-9a-fA-F]{{4,8}}:[0-9a-fA-F]{{2}}:[0-9a-fA-F]{{2}}\.[0-7]/information"
)


class KernelGpuView(NamedTuple):
    """What the kernel says about the cards, and whether anything sits between us and the kernel."""

    uuids: list[str] | None  # None = unreadable, empty, or read through a foreign mount
    foreign_mounts: list[str]  # "<path> <fstype>" per mount or file on the gpus path that is not procfs
    # Lower-cased UUID -> kernel device minor and PCI bus id, when the same read carried them.
    minors: dict[str, int] | None = None
    pcis: dict[str, str] | None = None
    # the validator's own read failed (SSH error, timeout), so None says nothing about the node's list
    read_failed: bool = False


def foreign_mounts_over_proc_nvidia_gpus(
    mountinfo: str, file_fs: str = "", *, host_view: bool = False, allow_reset_binds: bool = False
) -> list[str]:
    """Mounts or files at or under /proc/driver/nvidia/gpus whose filesystem is not procfs.

    The 2026-08-19 ban (providerban ddae45d9) recorded a tmpfs overlay on exactly this path: the
    "kernel" list on that host was the operator's. The executor runs in a GPU container, where
    libnvidia-container itself mounts a tmpfs at /proc/driver/nvidia and bind-mounts each host
    gpus/<bus id> directory into it; a bind of the real procfs shows fstype `proc`, a bind taken
    from a host overlay shows the overlay's fstype. Only the gpus subtree is judged, so the
    runtime's own tmpfs one level up is not a finding. `file_fs` is the `stat -f '%n %T'` row per
    information file: a plain file written into that tmpfs, with the card's proc bind removed, is
    on no mount of its own, and shows here as `tmpfs` instead of `proc`. The `stat '%n|%F'` rows
    (no -L) in the same text catch the last shape: a symlink to some other procfs file, which is on
    procfs too but is not a regular file. A `proc` mount on the gpus subtree must be the bind of
    its own path (mountinfo root == mount point without /proc), not of another procfs file.

    `host_view` judges the host's own mount table (PID 1's mountinfo). A host has no reason to
    mount anything at or under /proc/driver/nvidia, so there every such mount is foreign, the
    runtime's tmpfs and proc binds included: with them the table is a container's, not a host's.

    `allow_reset_binds` (DAH-7076, only for the container's evidence when the host list decides) passes one more
    shape: a proc bind of its own path whose root carries the kernel's `//deleted` marker, which a GPU reset leaves.
    """
    found: list[str] = []
    for line in mountinfo.splitlines():
        fields = line.split()
        # mountinfo: id parent major:minor root mount_point options [optional…] - fstype source super
        if len(fields) < 7 or "-" not in fields[6:]:
            continue
        root, mount_point, fstype = fields[3], fields[4], fields[fields.index("-", 6) + 1]
        on_gpus = mount_point == PROC_NVIDIA_GPUS_PATH or mount_point.startswith(
            PROC_NVIDIA_GPUS_PATH + "/"
        )
        if host_view and (
            mount_point == PROC_NVIDIA_PATH or mount_point.startswith(PROC_NVIDIA_PATH + "/")
        ):
            found.append(f"{mount_point} {fstype}")
        elif on_gpus and fstype != "proc":
            found.append(f"{mount_point} {fstype}")
        elif on_gpus and root != mount_point[len("/proc") :] and not (
            allow_reset_binds and root == mount_point[len("/proc") :] + "//deleted"
        ):
            found.append(f"{mount_point} proc:{root}")
    for line in file_fs.splitlines():
        if not line.strip():
            continue
        if "|" in line:
            path, _, kind = line.strip().partition("|")
        elif " " in line.strip():
            path, _, kind = line.strip().rpartition(" ")
            kind = "" if kind == "proc" else kind
        else:
            path, kind = line.strip(), ""
        # a stat row whose path is not <gpus>/<pci bus id>/information is foreign too: the peer
        # names the directories under a tmpfs, so a name with a newline would split its own row
        if kind not in ("", *INFORMATION_FILE_KINDS) or not _INFORMATION_FILE_RE.fullmatch(path):
            found.append(f"{path} {kind or 'unexpected path'}")
    return found[:FOREIGN_MOUNTS_NAMED]


async def read_kernel_gpu_view(
    ssh: asyncssh.SSHClientConnection, *, host_view: bool = False
) -> KernelGpuView:
    """The container's list, or with `host_view` the host's whole list (see _read_kernel_gpu_views)."""
    return (await _read_kernel_gpu_views(ssh, host_view=host_view))[1]


async def read_host_kernel_gpu_views(
    ssh: asyncssh.SSHClientConnection,
) -> tuple[KernelGpuView, KernelGpuView]:
    """One host read (DAH-7076): this executor's own cards as the host lists them, and the host's whole list.

    The own view's foreign mounts are the container's own gpus path's (r510), never the host table's.

    A host shared by several executors lists every executor's cards; only the cards under the container's own
    /proc/driver/nvidia/gpus are this executor's, so the first view is the one its bans and specs use. The
    second is the same read's whole list, the full inventory a container handed a subset is checked against.
    """
    return await _read_kernel_gpu_views(ssh, host_view=True)


async def _read_kernel_gpu_views(
    ssh: asyncssh.SSHClientConnection, *, host_view: bool = False
) -> tuple[KernelGpuView, KernelGpuView]:
    """GPU UUIDs as the kernel driver reports them in /proc/driver/nvidia/gpus/*/information.

    DAH-2662: the ban list is matched against the UUIDs the host *reports* (NVML, which an
    `ld.so.preload` shim rewrites — the 2026-08-10 case incremented the last hex digit). procfs is
    the one inventory that shim does not author, so bans are matched against it too. `uuids` is
    None when the read fails or procfs is empty/unreadable: the caller falls back to the reported
    list (fail-open, as before), never treats "unreadable" as a spoof.

    A foreign mount over the gpus path (the 2026-08-19 kit: tmpfs on /proc/driver/nvidia/gpus) is
    different: what it serves is not the kernel's, so `uuids` is None and `foreign_mounts` names
    the mounts for the caller to judge.

    The read is bounded: it runs on the fatal-check path of every executor every cycle, and a
    wedged host would otherwise hold the check open for the executor's whole validation budget.
    A timeout is one more "unreadable" (None), never a failure of the host.

    `host_view` reads the same files through PID 1's root (HOST_PID1_ROOT) and judges PID 1's
    mount table instead, with the same rules plus one: no mount at or under /proc/driver/nvidia.
    A container that was handed a subset of the cards sees only those under its own /proc; the
    host's list is the full one. Same bound, same fail-open None.
    """
    what = "host kernel GPU view" if host_view else "kernel GPU UUID read"
    try:
        res = await asyncio.wait_for(
            ssh.run(HOST_KERNEL_GPU_VIEW_CMD if host_view else KERNEL_GPU_VIEW_CMD),
            timeout=KERNEL_GPU_UUID_READ_TIMEOUT_SECONDS,
        )
        if res.exit_status is None:
            # the channel closed before the command reported: our read never finished
            raise ConnectionError("kernel GPU view read ended with no exit status")
        if res.exit_status != 0:
            raise RuntimeError(
                "NVIDIA /proc GPU view query failed on executor: "
                f"exit_status={res.exit_status}, stdout={res.stdout!r}, stderr={res.stderr!r}"
            )
        mountinfo, _, rest = (res.stdout or "").partition(KERNEL_GPU_FS_SEPARATOR)
        file_fs, _, uuid_lines = rest.partition(KERNEL_GPU_VIEW_SEPARATOR)
        container_evidence = ""
        if host_view:
            # judged as the paths the host itself has; a row without the prefix stays as it is
            file_fs = "\n".join(line.removeprefix(HOST_PID1_ROOT) for line in file_fs.splitlines())
            uuid_lines, found, container_evidence = uuid_lines.partition(HOST_CONTAINER_MOUNTS_SEPARATOR)
            if not found:
                raise RuntimeError("host GPU view printed no container evidence")
    except Exception as exc:
        if host_view:
            logger.info(
                _m("%s failed: %s", {"executor_peer": _ssh_peer(ssh)}), what, repr(exc)[:500]
            )
            return _both(KernelGpuView(uuids=None, foreign_mounts=[]))
        # fail-open by design; the line is what tells ops the kernel view was missing on this host
        logger.warning(
            _m(
                "kernel GPU UUID read failed, bans matched on the reported list only: %s",
                {"executor_peer": _ssh_peer(ssh)},
            ),
            repr(exc)[:500],
        )
        # RuntimeError is the node's own command failing; anything else is our SSH read
        return _both(KernelGpuView(uuids=None, foreign_mounts=[], read_failed=not isinstance(exc, RuntimeError)))
    foreign_mounts = foreign_mounts_over_proc_nvidia_gpus(mountinfo, file_fs, host_view=host_view)
    if foreign_mounts and host_view:
        # the usual case: PID 1 is the container's own init, so this is its mount table again
        logger.info(
            _m("%s not usable, mounts over %s: %s", {"executor_peer": _ssh_peer(ssh)}),
            what,
            PROC_NVIDIA_PATH,
            foreign_mounts,
        )
        # the own view carries no mounts: an unusable host table is no finding on this executor
        return KernelGpuView(uuids=None, foreign_mounts=[]), KernelGpuView(uuids=None, foreign_mounts=foreign_mounts)
    if host_view:
        # r510: the container's own gpus names pick this executor's cards, so an overlay there is this executor's
        # foreign mount, as on main; only the reset's stale bind passes, and every name must be a bus id (checked as
        # an information path)
        container_mounts, _, container_files = container_evidence.partition(HOST_CONTAINER_FILES_SEPARATOR)
        foreign_mounts = foreign_mounts_over_proc_nvidia_gpus(
            container_mounts, container_files, allow_reset_binds=True
        )
    if foreign_mounts:
        logger.warning(
            _m("foreign mount over %s: %s", {"executor_peer": _ssh_peer(ssh)}),
            PROC_NVIDIA_GPUS_PATH,
            foreign_mounts,
        )
        return _both(KernelGpuView(uuids=None, foreign_mounts=foreign_mounts))
    own_lines, _, all_lines = (
        uuid_lines.partition(HOST_ALL_CARDS_SEPARATOR) if host_view else (uuid_lines, "", uuid_lines)
    )
    # positive evidence: every UUID row must come from a file stat placed on procfs; a host whose
    # stat printed nothing is unreadable (None), not a finding
    procfs_rows = [line for line in file_fs.splitlines() if line.strip().endswith(" proc")]
    views = []
    for lines in (own_lines, all_lines):
        minors, pcis = _parse_uuid_minor_pci_csv(lines)
        uuids = list(minors)
        if len(procfs_rows) < len(uuids):
            logger.warning(
                _m("%s had no procfs evidence for every card; withheld", {"executor_peer": _ssh_peer(ssh)}),
                what,
            )
            return _both(KernelGpuView(uuids=None, foreign_mounts=[]))
        views.append(
            KernelGpuView(
                uuids=uuids or None,
                foreign_mounts=[],
                minors=minors or None,
                pcis=pcis or None,
            )
        )
    return views[0], views[1]


def _both(view: KernelGpuView) -> tuple[KernelGpuView, KernelGpuView]:
    return view, view

async def query_gpu_minor_map_from_proc(
    ssh: asyncssh.SSHClientConnection,
    *,
    host_probe: PrerunHostProbe | None = None,
) -> dict[str, int]:
    if host_probe is not None and host_probe.gpu_minor_map_stdout is not None:
        return _parse_uuid_minor_csv(host_probe.gpu_minor_map_stdout)
    res = await ssh.run(HOST_PROC_GPU_INFO_CMD)
    if res.exit_status != 0:
        raise RuntimeError(
            "NVIDIA /proc GPU minor query failed on executor: "
            f"exit_status={res.exit_status}, stdout={res.stdout!r}, stderr={res.stderr!r}"
        )
    return _parse_uuid_minor_csv(res.stdout)


async def has_lowest_uuid_gpu_of_server(ssh: asyncssh.SSHClientConnection, gpu_uuids: Sequence[str]) -> bool:
    """Raises ValueError when the server's list is empty: nobody knows then."""
    res = await ssh.run(SERVER_GPU_INFO_CMD, timeout=KERNEL_GPU_UUID_READ_TIMEOUT_SECONDS)
    if res.exit_status != 0:
        raise RuntimeError(f"Server GPU query failed: exit_status={res.exit_status}")
    return min(_parse_uuid_minor_csv(res.stdout)) in gpu_uuids


async def _query_gpu_minor_map_from_nvidia_smi_xml(
    ssh: asyncssh.SSHClientConnection,
) -> dict[str, int]:
    res = await ssh.run("nvidia-smi -q -x")
    if res.exit_status != 0:
        raise RuntimeError(
            "nvidia-smi XML query failed on executor: "
            f"exit_status={res.exit_status}, stdout={res.stdout!r}, stderr={res.stderr!r}"
        )
    return _parse_nvidia_smi_xml_minor_map(res.stdout)


def shared_device_nodes_command(*, is_whole_host_rental: bool, whole_host_only: bool = False) -> str:
    """The `sh` command listing the shared device nodes a rental of this shape gets.

    ``whole_host_only`` prints just the nodes a whole-host rental gets ON TOP of a partial one (the
    NVSwitch and NVLink nodes, the RDMA verbs devices and the IMEX channel nodes), in the order the
    full command prints them after the common nodes — the pre-run probe (DAH-3257) lists both parts
    once and picks later.
    """
    # A partial rental gets the set NVIDIA's container runtime injects (control, modeset, uvm); CUDA,
    # NVLS included, needs nothing more. The NVSwitch and NVLink nodes drive the fabric every GPU of the
    # host shares, so only a rental of the whole host gets them.
    common_globs = "/dev/nvidiactl /dev/nvidia-modeset /dev/nvidia-uvm /dev/nvidia-uvm-tools"
    # DAH-6184: $nvswitch_globs is set by the prefix below. This SSH runs inside the executor
    # container, where nvidia-modprobe creates /dev/nvidia-nvswitchctl on every host with the
    # driver loaded; the host dockerd has no such node without a switch and fails the create.
    whole_host_globs = (
        "$nvswitch_globs /dev/nvidia-nvlink[0-9]* $rdma_globs"
    )
    if whole_host_only:
        globs = whole_host_globs
    elif is_whole_host_rental:
        globs = f"{common_globs} {whole_host_globs}"
    else:
        globs = common_globs
    # /proc is the host kernel's, so its switch list holds inside the container too.
    nvswitch_prefix = (
        'nvswitch_globs=""; '
        '[ -n "$(ls -A /proc/driver/nvidia-nvswitch/devices 2>/dev/null)" ] && '
        'nvswitch_globs="/dev/nvidia-nvswitchctl /dev/nvidia-nvswitch[0-9]*"; '
    )
    # The verbs devices come from /sys, the host kernel's list: /dev here is a copy from when the executor started, and
    # a node gone since then fails the create.
    rdma_prefix = (
        'rdma_globs=""; for v in /sys/class/infiniband_verbs/uverbs[0-9]*; do '
        '[ -e "$v" ] && rdma_globs="${rdma_globs:-/dev/infiniband/rdma_cm} /dev/infiniband/${v##*/}"; done; '
    )
    cmd = (
        f"{nvswitch_prefix + rdma_prefix if is_whole_host_rental else ''}for p in {globs}; do "
        '[ -e "$p" ] && printf "%s\\n" "$p"; '
        "done"
    )
    if is_whole_host_rental:
        # Never /dev/nvidia-caps/*: nvidia-modprobe makes those nodes on demand, so after a host reboot they
        # can be absent, and a --device naming one makes dockerd refuse to restart the container at all.
        cmd += "; find /dev/nvidia-caps-imex-channels -mindepth 1 -maxdepth 1 -print 2>/dev/null || true"
    return cmd


async def _query_shared_nodes(
    ssh: asyncssh.SSHClientConnection,
    *,
    is_whole_host_rental: bool = True,
    host_probe: PrerunHostProbe | None = None,
) -> tuple[str, ...]:
    """Enumerate shared NVIDIA control nodes, and the RDMA verbs nodes, that exist on the host.

    No rental gets /dev/nvidia-caps/* (see shared_device_nodes_command). On a partial-host rental
    this also skips the IMEX channel nodes, the NVSwitch and NVLink nodes and every RDMA device —
    all of them belong to the host as a whole, and forwarding them would hand a tenant
    control nodes of a GPU or a card another tenant is renting on the same box.

    A whole-host rental gets the verbs devices unconditionally. It rode a separate
    ENABLE_RDMA_DEVICE_PASSTHROUGH switch while RDMA from inside a container was unproven; that
    switch has been on in prod since DAH-2571 and a multi-node cluster rental (DAH-2620) cannot
    work without the devices at all, so the second rubber-stamp is gone and the only gate left is
    the whole-host rule below. Only the `uverbs*` nodes and `rdma_cm` are ever forwarded, never the
    /dev/infiniband directory:
    that also carries `issm*`, the subnet-manager interface, and `umad*`, raw MAD access. A renter
    holding `issm` can interfere with the fabric every other tenant on it depends on (DAH-2571).
    """
    if host_probe is not None:
        probed = host_probe.shared_nodes_for(is_whole_host_rental=is_whole_host_rental)
        if probed is not None:
            return probed
    res = await ssh.run(shared_device_nodes_command(is_whole_host_rental=is_whole_host_rental))
    return _stdout_lines(res.stdout)


def _stdout_lines(stdout: str) -> tuple[str, ...]:
    return tuple(line.strip() for line in stdout.splitlines() if line.strip())


def _parse_uuid_minor_csv(stdout: str) -> dict[str, int]:
    uuid_to_minor: dict[str, int] = {}
    for line in _stdout_lines(stdout):
        uuid, _, minor = line.partition(",")
        try:
            uuid_to_minor[uuid.strip()] = int(minor.strip())
        except ValueError:
            continue
    return uuid_to_minor


def parse_complete_counted_gpu_list(stdout: str) -> dict[str, int] | None:
    # COUNTED_HOST_GPU_LIST_CMD output: None unless every counted entry parsed into a row
    # the procfs loop skips an unreadable entry and the parser a bad row: only a full count proves a card gone
    entries, _, rows = stdout.partition("\n")
    uuid_to_minor = _parse_uuid_minor_csv(rows)
    if not uuid_to_minor or entries.strip() != str(len(uuid_to_minor)):
        return None
    return uuid_to_minor


def _parse_uuid_minor_pci_csv(stdout: str) -> tuple[dict[str, int], dict[str, str]]:
    """`uuid, minor, pci` rows from the kernel view command; a row without a valid minor is dropped."""
    minors: dict[str, int] = {}
    pcis: dict[str, str] = {}
    for line in _stdout_lines(stdout):
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2 or not parts[0]:
            continue
        try:
            minors[parts[0]] = int(parts[1])
        except ValueError:
            continue
        if len(parts) >= 3 and parts[2]:
            pcis[parts[0]] = parts[2].lower()
    return minors, pcis


def _parse_nvidia_smi_xml_minor_map(stdout: str) -> dict[str, int]:
    try:
        root = ET.fromstring(stdout)
    except ET.ParseError as exc:
        raise RuntimeError("nvidia-smi XML output could not be parsed") from exc

    uuid_to_minor: dict[str, int] = {}
    for gpu in root.iter():
        if _xml_local_name(gpu.tag) != "gpu":
            continue

        uuid = _xml_child_text(gpu, "uuid")
        minor = _xml_child_text(gpu, "minor_number")
        if not uuid or not minor:
            continue
        try:
            uuid_to_minor[uuid.strip()] = int(minor.strip())
        except ValueError:
            continue
    return uuid_to_minor


def _xml_child_text(parent: ET.Element, child_name: str) -> str | None:
    for child in parent:
        if _xml_local_name(child.tag) == child_name:
            return child.text
    return None


def _xml_local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


if __name__ == "__main__":
    # Ad-hoc smoke run against a real GPU host. Connects, prints what
    # build_gpu_flags() would emit for whole-host and partial rentals.
    import asyncio

    HOST = "69.19.136.107"
    USER = "shadeform"

    async def _main() -> None:
        async with node_ssh_connect(HOST, username=USER, known_hosts=None) as ssh:
            print("=" * 60)
            print(f"host: {USER}@{HOST}")
            uuids_raw = await ssh.run(
                "nvidia-smi --query-gpu=uuid --format=csv,noheader"
            )
            visible = _stdout_lines(uuids_raw.stdout)
            print(f"visible GPUs: {visible}")
            print("=" * 60)

            print("\n[whole-host rental]")
            print(await build_gpu_flags(ssh, gpu_uuids=None))

            if visible:
                first = visible[0].rstrip(",")
                print(f"\n[partial rental: {first}]")
                print(await build_gpu_flags(ssh, gpu_uuids=[first]))

    asyncio.run(_main())
