"""DAH-6697: a Volume's s3fs plugin instance is made from the node's warmed copy, so a rental never pulls from Docker Hub.

Each Volume gets its own plugin instance (DAH-2512: one credential pair per instance). `docker plugin install` resolves the
plugin on the registry every time, so every Volume rental used to make a Docker Hub round trip, and a reset or TLS timeout on it
failed the rental (15 Nov node 72d90b60, 18 Nov node 9881eb48). The executor now installs the pinned build once per node under
S3FS_PLUGIN_TEMPLATE_ALIAS and leaves it disabled (executor services/s3fs_plugin_warm.py). A rental makes its instance with
`docker plugin create` from that plugin's local files, which reads nothing from the registry. A node not warmed yet keeps the
old route: `docker plugin install` for the Volume, with its retry (docker_service._install_s3fs_plugin_instance).
"""

import shlex

# the warmed plugin; the executor's services/s3fs_plugin_warm.py installs it under the same name. Never enabled or configured,
# it only serves as the files every instance is made from
S3FS_PLUGIN_TEMPLATE_ALIAS = "lium-s3fs-template"
# the pinned build's one layer (its config's rootfs.diff_ids; Docker Hub manifest
# sha256:6c66443497c0e8c4258462b5ef1eae47b6b1da63d41c5ea969260c8dc5617867 of S3FS_PLUGIN_IMAGE). dockerd checks the layer
# against it on install, so a warmed plugin carrying it holds the pinned files. A republish of the tag updates it here and in
# the executor's copy
S3FS_PLUGIN_DIFF_ID = "sha256:85fb3ced1a33e10ce889e49c26f25fc4df4ad3000fd8c55b9f192779ac305750"
# `docker plugin create` computes a new layer digest from the directory it is given, so an instance made from the warmed copy is
# told by this description, which create keeps in its config
S3FS_PLUGIN_COPY_DESCRIPTION = "lium s3fs plugin copy of " + S3FS_PLUGIN_DIFF_ID
# links the files and lets dockerd store a 54 MB layer
S3FS_PLUGIN_CREATE_TIMEOUT_SECONDS = 150

# Executed by the executor's Python against the host's dockerd. The executor has host PID access, so the host's Docker data
# root is under /proc/1/root (as in loopback_plugin_setup); the docker CLI reads `plugin create`'s directory from there.
# Exit 0: the instance exists. Any other exit: no instance was made, and stderr says why; the caller installs instead.
_SCRIPT = r"""
import json
import os
import shutil
import subprocess
import sys

docker, host_root, template, diff_id, description, alias, create_timeout = sys.argv[1:]

def run(*args, timeout=60):
    return subprocess.run([docker, *args], capture_output=True, text=True, check=False, timeout=timeout)

def fail(reason):
    print(reason, file=sys.stderr)
    sys.exit(1)

if run("plugin", "inspect", alias).returncode == 0:
    print("plugin " + alias + " already exists")
    sys.exit(0)
found = run("plugin", "inspect", "-f", "{{json .}}", template)
if found.returncode:
    fail("the node has no warmed s3fs plugin yet")
plugin = json.loads(found.stdout)
config = plugin.get("Config") or {}
if (config.get("rootfs") or {}).get("diff_ids") != [diff_id]:
    fail("the warmed s3fs plugin is not the pinned build")
if plugin.get("Enabled"):
    fail("the warmed s3fs plugin is enabled, so its files may have changed")
root = run("info", "--format", "{{.DockerRootDir}}").stdout.strip()
plugin_id = plugin.get("Id") or ""
if not root.startswith("/") or ".." in root.split("/") or not plugin_id.isalnum():
    fail("cannot locate the warmed s3fs plugin's files")
source = host_root + root + "/plugins/" + plugin_id + "/rootfs"
instance = host_root + root + "/lium-s3fs-instance-" + alias
shutil.rmtree(instance, ignore_errors=True)
try:
    os.makedirs(instance)
    # linked, not copied (same filesystem). The marker gives each instance files of its own: dockerd refuses a second
    # plugin made from byte-identical files ("content ... already exists")
    linked = subprocess.run(["cp", "-al", source, instance + "/rootfs"], capture_output=True, text=True)
    if linked.returncode:
        fail("linking the warmed s3fs plugin's files failed: " + linked.stderr.strip()[-200:])
    with open(instance + "/rootfs/.lium-instance", "w") as marker:
        marker.write(alias + "\n")
    config = {k: v for k, v in config.items() if k.lower() not in ("description", "rootfs", "dockerversion")}
    config["Description"] = description
    with open(instance + "/config.json", "w") as out:
        json.dump(config, out)
    created = run("plugin", "create", alias, instance, timeout=float(create_timeout))
    if created.returncode:
        fail("plugin create failed: " + created.stderr.strip()[-300:])
finally:
    shutil.rmtree(instance, ignore_errors=True)
print("s3fs plugin " + alias + " made from the warmed copy")
"""


def s3fs_instance_from_copy_command(alias: str, host_root: str = "/proc/1/root", docker: str = "/usr/bin/docker") -> str:
    """Create this Volume's plugin instance (disabled) from the node's warmed copy; exit non-zero when it cannot."""
    return shlex.join(
        (
            "python3",
            "-c",
            _SCRIPT,
            docker,
            host_root,
            S3FS_PLUGIN_TEMPLATE_ALIAS,
            S3FS_PLUGIN_DIFF_ID,
            S3FS_PLUGIN_COPY_DESCRIPTION,
            alias,
            str(S3FS_PLUGIN_CREATE_TIMEOUT_SECONDS),
        )
    )
