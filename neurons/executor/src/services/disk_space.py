"""Free disk for a docker pull. Imports nothing heavy: the standalone gpus_utility.py ships it."""

import os
from dataclasses import dataclass

import psutil

HOST_ROOT = "/proc/1/root"


@dataclass(frozen=True)
class FreeDiskForAnImage:
    root_bytes: int  # "/": the one reading that can skip a pull
    lowest_bytes: int  # the least of "/" and Docker's data root: the pull needs the room there too


def free_disk_for_an_image(docker_root: str | None) -> FreeDiskForAnImage:
    """Free space on "/" and the least of it and Docker's data root (``docker info`` DockerRootDir).

    The data root can be another filesystem than "/". It is a host path; in the executor
    container (pid: host) the host's filesystem is under /proc/1/root.
    """
    free = psutil.disk_usage("/").free
    root = docker_root if isinstance(docker_root, str) else ""
    seen = next((p for p in (HOST_ROOT + root, root) if root.startswith("/") and os.path.isdir(p)), None)
    return FreeDiskForAnImage(free, min(free, psutil.disk_usage(seen).free) if seen else free)
