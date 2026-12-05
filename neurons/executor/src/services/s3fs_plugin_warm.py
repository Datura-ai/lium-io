"""DAH-6697: keep one copy of the s3fs volume plugin on the node, so a Volume rental never pulls it from Docker Hub.

The validator makes each Volume's plugin instance with `docker plugin create` from this copy's files (validators
services/s3fs_plugin_copy.py). The copy is installed once, disabled, under TEMPLATE_ALIAS: the same dockerd install the rent
path used per Volume, now made off the rent path. It is never enabled or configured, so its files stay those of the pinned
build, which dockerd checked on install.
"""

import asyncio

import docker

from core.logger import get_logger

logger = get_logger(__name__)

# the names and digest the validator's services/s3fs_plugin_copy.py reads; keep them equal
TEMPLATE_ALIAS = "lium-s3fs-template"
PLUGIN_IMAGE = "daturaai/compute-subnet-validator:s3fs-volume-plugin"
PINNED_DIFF_ID = "sha256:85fb3ced1a33e10ce889e49c26f25fc4df4ad3000fd8c55b9f192779ac305750"
CHECK_INTERVAL_SECONDS = 6 * 3600
RETRY_SECONDS = 600


def _is_pinned(plugin) -> bool:
    return (plugin.attrs.get("Config") or {}).get("rootfs", {}).get("diff_ids") == [PINNED_DIFF_ID]


def warm_s3fs_plugin(client: "docker.DockerClient") -> str:
    """Make sure the node holds the pinned plugin, disabled, under TEMPLATE_ALIAS; returns what it did."""
    try:
        plugin = client.plugins.get(TEMPLATE_ALIAS)
    except docker.errors.NotFound:
        plugin = None
    if plugin is not None:
        if _is_pinned(plugin) and not plugin.enabled:
            return "already warm"
        # another build (a republished tag) or one enabled by hand, whose files may have changed
        plugin.remove(force=True)
    # pulls disabled; no digest reference: dockerd <25.0.3 can panic on one (loopback_plugin_setup)
    plugin = client.plugins.install(PLUGIN_IMAGE, TEMPLATE_ALIAS)
    if not _is_pinned(plugin):
        plugin.remove(force=True)
        raise RuntimeError(f"{PLUGIN_IMAGE} is not the pinned build ({PINNED_DIFF_ID})")
    return "installed"


async def run_s3fs_plugin_warm() -> None:
    while True:
        try:
            result = await asyncio.to_thread(warm_s3fs_plugin, docker.from_env())
            logger.info(f"s3fs plugin copy: {result}")
            delay = CHECK_INTERVAL_SECONDS
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"s3fs plugin copy failed, retrying in {RETRY_SECONDS}s: {e}")
            delay = RETRY_SECONDS
        await asyncio.sleep(delay)
