"""Free disk for a docker pull. Imports nothing heavy: the standalone gpus_utility.py ships it."""

import os

import psutil

HOST_ROOT = "/proc/1/root"


def free_bytes_for_an_image(docker_root: str | None) -> int:
    """The least free space of "/" and Docker's data root (``docker info`` DockerRootDir).

    The data root can be another filesystem than "/": a pull needs the room there too. It is a
    host path; in the executor container (pid: host) the host's filesystem is under /proc/1/root.
    """
    free = psutil.disk_usage("/").free
    root = docker_root if isinstance(docker_root, str) else ""
    seen = next((p for p in (HOST_ROOT + root, root) if root.startswith("/") and os.path.isdir(p)), None)
    return min(free, psutil.disk_usage(seen).free) if seen else free
