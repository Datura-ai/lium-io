import json
import os
import posixpath
import subprocess
import sys
from dataclasses import dataclass


WORKSPACE_PATH = "/workspace"
LIUM_CIPHER_MOUNT = "/lium-cipher"


def load_secrets() -> str:
    """Read the validator's credentials, one JSON line on stdin (shared by backup/restore; never a file on the node).

    The S3 keys stay in this process's environment, for aws_credentials() to hand aws on its stdin;
    the API auth token is returned.
    """
    secrets = json.loads(sys.stdin.readline())
    os.environ["AWS_ACCESS_KEY_ID"] = secrets["aws_access_key_id"]
    os.environ["AWS_SECRET_ACCESS_KEY"] = secrets["aws_secret_access_key"]
    return secrets["auth_token"]


# The S3 keys reach aws on its stdin, never `docker run -e`: docker keeps -e values in the container's config on the host.
# `read` takes one byte at a time from a pipe, so whatever follows the two lines (an upload stream) reaches aws untouched.
_AWS_WITH_STDIN_KEYS = (
    'IFS= read -r AWS_ACCESS_KEY_ID && IFS= read -r AWS_SECRET_ACCESS_KEY && '
    'export AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY && exec aws "$@"'
)


def aws_command(*aws_args: str) -> list[str]:
    """`docker run` of aws-cli that reads the S3 keys from the first two stdin lines (write aws_credentials() first)."""
    return ["/usr/bin/docker", "run", "--rm", "-i", "--entrypoint", "sh", "-e", "AWS_DEFAULT_REGION=us-east-1",
            "daturaai/aws-cli", "-c", _AWS_WITH_STDIN_KEYS, "aws", *aws_args]


def aws_credentials() -> bytes:
    return f"{os.environ['AWS_ACCESS_KEY_ID']}\n{os.environ['AWS_SECRET_ACCESS_KEY']}\n".encode()


def normalize_workspace_path(requested_path: str | None, volume_path: str | None) -> str:
    path = os.path.expanduser((requested_path or "").rstrip("/"))
    if not path:
        return WORKSPACE_PATH

    volume_root = os.path.expanduser((volume_path or "").rstrip("/")) or "/"
    if path == WORKSPACE_PATH or path.startswith(f"{WORKSPACE_PATH}/"):
        normalized = posixpath.normpath(path)
    elif os.path.isabs(path):
        if path == volume_root:
            normalized = WORKSPACE_PATH
        elif path.startswith(f"{volume_root}/"):
            normalized = posixpath.normpath(f"{WORKSPACE_PATH}{path[len(volume_root):]}")
        else:
            normalized = posixpath.normpath(posixpath.join(WORKSPACE_PATH, path.lstrip("/")))
    else:
        normalized = posixpath.normpath(posixpath.join(WORKSPACE_PATH, path))
    if normalized != WORKSPACE_PATH and not normalized.startswith(f"{WORKSPACE_PATH}/"):
        raise ValueError("Workspace path escapes /workspace")
    return normalized


def normalize_volume_path(requested_path: str | None, volume_path: str | None) -> str:
    path = os.path.expanduser((requested_path or "").rstrip("/"))
    volume_root = os.path.expanduser((volume_path or "").rstrip("/")) or "/"
    if not path:
        return volume_root
    if path == volume_root or path.startswith(f"{volume_root}/"):
        normalized = posixpath.normpath(path)
    elif os.path.isabs(path):
        normalized = posixpath.normpath(posixpath.join(volume_root, path.lstrip("/")))
    else:
        normalized = posixpath.normpath(posixpath.join(volume_root, path))
    if normalized != volume_root and not normalized.startswith(f"{volume_root}/"):
        raise ValueError(f"Path escapes volume root {volume_root}")
    return normalized


def require_container_running(container_name: str) -> None:
    result = subprocess.run(
        ["/usr/bin/docker", "inspect", "-f", "{{.State.Running}}", container_name],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or result.stdout.strip() != "true":
        raise RuntimeError(f"Container {container_name} is not running; backup and restore require a running pod")


def _running_containers_for_volume(volume_name: str, *, all_containers: bool = False) -> list[str]:
    command = ["/usr/bin/docker", "ps"]
    if all_containers:
        command.append("-a")
    command.extend(
        [
            f"--filter=volume={volume_name}",
            "--format",
            "{{.Names}}",
        ]
    )
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _container_volume_mount_destination(container_name: str, volume_name: str) -> str | None:
    inspect_format = '{{range .Mounts}}{{.Name}}\t{{.Destination}}\n{{end}}'
    result = subprocess.run(
        ["/usr/bin/docker", "inspect", "-f", inspect_format, container_name],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    for line in result.stdout.splitlines():
        parts = line.split("\t", 1)
        if len(parts) == 2 and parts[0] == volume_name:
            return parts[1]
    return None


def _volume_has_gocryptfs_conf(volume_name: str) -> bool:
    result = subprocess.run(
        [
            "/usr/bin/docker",
            "run",
            "--rm",
            "-v",
            f"{volume_name}:/probe:ro",
            "--entrypoint",
            "test",
            "daturaai/aws-cli",
            "-f",
            "/probe/gocryptfs.conf",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return True
    if result.returncode == 1:
        return False
    stderr = (result.stderr or "").strip()
    stdout = (result.stdout or "").strip()
    raise RuntimeError(
        f"Failed to probe gocryptfs.conf on volume {volume_name} "
        f"(exit={result.returncode}, stderr={stderr!r}, stdout={stdout!r})"
    )


@dataclass(frozen=True)
class VolumeAccess:
    volume_name: str
    volume_path: str
    encrypted: bool = False
    container_name: str | None = None

    def normalized_path(self, requested_path: str | None) -> str:
        if self.encrypted:
            return normalize_volume_path(requested_path, self.volume_path)
        return normalize_workspace_path(requested_path, self.volume_path)

    def docker_run_args(self) -> list[str]:
        if self.encrypted:
            raise ValueError("Encrypted workspace commands must run inside the rental container")
        return ["-v", f"{self.volume_name}:{WORKSPACE_PATH}"]

    def container_image_user(self) -> str | None:
        """The USER the rental image declares, or None when that user is root.

        Anything this class creates inside the plaintext mount runs as uid 0, so
        callers need this to hand the result back to the renter (DAH-2534).

        Raises when the user cannot be read: returning None there would be
        indistinguishable from a root image and would silently skip the hand-back,
        leaving the renter with a directory they cannot write to.
        """
        if not self.container_name:
            raise RuntimeError("container_image_user requires a rental container_name")
        result = subprocess.run(
            ["/usr/bin/docker", "inspect", "-f", "{{.Config.User}}", self.container_name],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Could not read the image USER of {self.container_name} "
                f"(exit={result.returncode}, stderr={(result.stderr or '').strip()!r})"
            )
        image_user: str = result.stdout.strip()
        if image_user in ("", "0", "root", "0:0", "root:root"):
            return None
        return image_user

    def docker_exec_args(self, entrypoint: str, interactive: bool = False) -> list[str]:
        if not self.encrypted or not self.container_name:
            raise ValueError("docker exec requires an encrypted rental container_name")
        # -u 0: the exec would otherwise inherit the renter image's USER and lose
        # write access to the plaintext mount (DAH-2534).
        command = ["/usr/bin/docker", "exec", "-u", "0"]
        if interactive:
            command.append("-i")
        command.extend([self.container_name, entrypoint])
        return command


def detect_volume_access(volume_name: str, volume_path: str) -> VolumeAccess:
    mounted: list[tuple[str, str]] = []
    for container_name in _running_containers_for_volume(volume_name):
        destination = _container_volume_mount_destination(container_name, volume_name)
        if destination:
            mounted.append((container_name, destination))

    encrypted = [
        container_name
        for container_name, destination in mounted
        if destination == LIUM_CIPHER_MOUNT
    ]
    if len(encrypted) > 1:
        raise RuntimeError(f"Volume {volume_name} is mounted encrypted in multiple running containers")
    if encrypted:
        container_name = encrypted[0]
        require_container_running(container_name)
        return VolumeAccess(
            volume_name=volume_name,
            volume_path=volume_path,
            encrypted=True,
            container_name=container_name,
        )

    for container_name in _running_containers_for_volume(volume_name, all_containers=True):
        destination = _container_volume_mount_destination(container_name, volume_name)
        if destination == LIUM_CIPHER_MOUNT:
            raise RuntimeError(
                f"Volume {volume_name} is encrypted (gocryptfs mount at {LIUM_CIPHER_MOUNT} "
                f"on container {container_name}) but no running container mounts it at "
                f"{LIUM_CIPHER_MOUNT}; refusing plain backup/restore of ciphertext"
            )

    if _volume_has_gocryptfs_conf(volume_name):
        raise RuntimeError(
            f"Volume {volume_name} contains gocryptfs.conf but no running container "
            f"mounts it at {LIUM_CIPHER_MOUNT}; refusing plain backup/restore of ciphertext"
        )

    return VolumeAccess(volume_name=volume_name, volume_path=volume_path, encrypted=False)
