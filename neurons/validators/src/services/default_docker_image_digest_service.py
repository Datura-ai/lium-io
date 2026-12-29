"""Fetch manifest digests for default cache-template docker images (DAH-2380).

The validator resolves the recommended image from the backend (image + tag only) and
compares the executor's local RepoDigest against a digest snapshot built here from Docker
Hub. The set of default images is read from the backend shared config (``SharedConfig``),
whose source of truth is the backend ``DOCKER_IMAGES`` list — no hardcoded copy here.
Uses the manifest-list media type so the digest matches what `docker pull` records in
RepoDigests on amd64 GPU nodes.

``fetch_default_image_digests`` returns a plain ``dict`` snapshot for one job cycle rather
than holding state: the validator fetches it at job-cycle start and threads it into the
pipeline context, so there is no shared mutable cache to keep in sync.
"""

from __future__ import annotations

import asyncio
import logging
import re

import aiohttp

from core.config import settings
from services.node_host import trusted_session

logger = logging.getLogger(__name__)

_MANIFEST_ACCEPT = (
    "application/vnd.docker.distribution.manifest.list.v2+json,"
    " application/vnd.docker.distribution.manifest.v2+json"
)
# The executor image and a rented image: a multi-arch tag pushed by buildx is an OCI index, which a registry
# does not serve to the Docker types alone. Template digests keep the Docker types the executor's
# cache side resolves with, so the two sides of the cache check cannot diverge.
OCI_OR_DOCKER_MANIFEST_ACCEPT = (
    "application/vnd.oci.image.index.v1+json,"
    " application/vnd.oci.image.manifest.v1+json, "
    + _MANIFEST_ACCEPT
)
_REGISTRY_AUTH_URL = "https://auth.docker.io/token"
_REGISTRY_API = "https://registry-1.docker.io/v2"
# registry host -> (token URL, token service, API): the registries the connector asks itself for a rent
_REGISTRIES = {
    "docker.io": (_REGISTRY_AUTH_URL, "registry.docker.io", _REGISTRY_API),
    "public.ecr.aws": ("https://public.ecr.aws/token/", "public.ecr.aws", "https://public.ecr.aws/v2"),
    "ghcr.io": ("https://ghcr.io/token", "ghcr.io", "https://ghcr.io/v2"),
}
# `[host/]repository[:tag][@digest]` in the registries' own charset
_IMAGE_REFERENCE = re.compile(
    rf"(?:({'|'.join(map(re.escape, _REGISTRIES))})/)?"
    r"([a-z0-9]+(?:[._-]+[a-z0-9]+)*(?:/[a-z0-9]+(?:[._-]+[a-z0-9]+)*)*)"
    r"(?::([A-Za-z0-9_][A-Za-z0-9_.-]{0,127}))?(?:@(sha256:[0-9a-f]{64}))?"
)
# A normal lookup takes 0.2-1.7 s and runs while the SSH connects. The daemon path after it is no safe fallback:
# on some nodes the registry rate-limits or never answers the daemon, and the rent fails.
_RENT_PATH_DIGEST_TIMEOUT_SECONDS = 5


def shared_config_image_refs() -> tuple[str, ...]:
    """Default cache-template image refs derived from the backend shared config.

    The single source of truth is the backend ``DOCKER_IMAGES`` list, published
    verbatim on ``/v1/shared-config`` as ``default_docker_images`` (full metadata
    dicts); the ``repo:tag`` refs are derived here from the ``image``/``tag`` keys.
    ``SharedConfigClient`` falls back to the packaged lium-core default when the
    backend is unreachable, so the returned tuple is always valid. An entry missing
    ``image`` or ``tag`` is skipped (fail open) rather than producing a broken ref.
    """
    from core.config import shared_client

    refs: list[str] = []
    for entry in shared_client.config.default_docker_images:
        image = entry.get("image")
        tag = entry.get("tag")
        if image and tag:
            refs.append(f"{image}:{tag}")
        else:
            logger.warning("Skipping malformed default docker image entry: %r", entry)
    return tuple(refs)


async def fetch_registry_digest(
    session: aiohttp.ClientSession,  # type only  # noqa: TID251
    image_ref: str,
    accept: str = _MANIFEST_ACCEPT,
    host: str = "docker.io",
    credentials: tuple[str, str] | None = None,
) -> str | None:
    """Return the registry manifest digest for ``repository:tag`` or ``repository@digest``, or None on any error."""
    repository, _, reference = image_ref.partition("@" if "@" in image_ref else ":")
    if not repository or not reference:
        return None
    auth_url, service, api = _REGISTRIES[host]
    try:
        async with session.get(
            auth_url,
            params={"service": service, "scope": f"repository:{repository}:pull"},
            auth=aiohttp.BasicAuth(*credentials, encoding="utf-8") if credentials else None,
        ) as token_response:
            token_response.raise_for_status()
            token = (await token_response.json()).get("token")
        if not token:
            return None

        async with session.head(
            f"{api}/{repository}/manifests/{reference}",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": accept,
            },
        ) as manifest_response:
            manifest_response.raise_for_status()
            # The Docker-Content-Digest response header is already a bare ``sha256:…``.
            return manifest_response.headers.get("Docker-Content-Digest") or None
    except Exception as exc:
        logger.warning("Failed to fetch registry digest for %s: %s", image_ref, exc)
        return None


async def fetch_default_image_digests() -> dict[str, str]:
    """Snapshot of ``image_ref -> bare sha256 digest`` for one job cycle.

    Fail-open per ref: a ref whose fetch fails this cycle is simply *absent* from the
    snapshot, so the verification check finds no digest to compare against and skips
    (rather than mismatching a re-pushed tag and zeroing an honest miner's score —
    DAH-2380). The list of refs comes from the backend shared config.
    """
    image_refs = shared_config_image_refs()
    digests: dict[str, str] = {}
    timeout = aiohttp.ClientTimeout(total=30)
    async with trusted_session(timeout=timeout) as session:
        for image_ref in image_refs:
            digest = await fetch_registry_digest(session, image_ref)
            if digest:
                digests[image_ref] = digest

    failed = [ref for ref in image_refs if ref not in digests]
    if failed:
        logger.warning(
            "No default docker image digest for %d ref(s) this cycle "
            "(check fails open for these): %s",
            len(failed),
            ", ".join(failed),
        )
    if digests:
        logger.info(
            "Fetched %d default docker image digest(s) from Docker Hub",
            len(digests),
        )
    return digests


async def fetch_image_digest(
    image: str, accept: str = _MANIFEST_ACCEPT, credentials: tuple[str, str] | None = None
) -> str | None:
    """Registry digest of a Docker Hub, public ECR or ghcr.io image; None for any other reference or error.

    Asked with the rent's `credentials` if it has any, then anonymously. The renter writes the image name, so
    only these registries and their own charset reach the URL; any other name stays with the host's daemon.
    """
    match = _IMAGE_REFERENCE.fullmatch(image)
    if match is None:
        return None
    host, repository, tag, digest = match.groups()
    host = host or "docker.io"
    if host == "docker.io":
        namespace, slash, _ = repository.partition("/")
        if not slash:
            repository = f"library/{repository}"
        elif "." in namespace or namespace == "localhost":  # docker reads it as another registry's host
            return None
    reference = f"{repository}@{digest}" if digest else f"{repository}:{tag or ''}"
    for login in dict.fromkeys((credentials, None)):
        # one bound for the token request and the HEAD together; aiohttp's `total` bounds each request alone
        try:
            async with asyncio.timeout(_RENT_PATH_DIGEST_TIMEOUT_SECONDS), trusted_session() as session:
                if found := await fetch_registry_digest(session, reference, accept, host, login):
                    return found
        except TimeoutError:
            logger.warning("Digest lookup for %s gave no answer in %s s", image, _RENT_PATH_DIGEST_TIMEOUT_SECONDS)
    return None


def _executor_image_ref() -> str:
    """EXECUTOR_IMAGE_REF as Docker Hub's registry API names it: an image without a namespace is under library/."""
    ref = settings.EXECUTOR_IMAGE_REF
    return ref if "/" in ref.partition(":")[0] else f"library/{ref}"


async def fetch_executor_image_digest() -> str | None:
    ref = _executor_image_ref()
    timeout = aiohttp.ClientTimeout(total=30)
    async with trusted_session(timeout=timeout) as session:
        return await fetch_registry_digest(session, ref, accept=OCI_OR_DOCKER_MANIFEST_ACCEPT)


# digest -> (published, monotonic time read). A build stays published; "not ours" is re-read after the TTL.
_executor_build_cache: dict[str, tuple[bool, float]] = {}
_NOT_PUBLISHED_TTL_SECONDS = 600


async def executor_build_published(digest: str | None) -> bool | None:
    """Whether `digest` is a build in EXECUTOR_IMAGE_REF's repository. False: no digest, or the registry
    has no such manifest (404), now or at its last answer. None: no answer now and none known from before
    (the caller fails open)."""
    if not digest:
        return False
    cached = _executor_build_cache.get(digest)
    now = asyncio.get_running_loop().time()
    if cached is not None and (cached[0] or now - cached[1] < _NOT_PUBLISHED_TTL_SECONDS):
        return cached[0]
    last_answer = False if cached else None  # the last answer holds until the registry gives a new one
    repository = _executor_image_ref().partition(":")[0]
    try:
        async with trusted_session(timeout=aiohttp.ClientTimeout(total=15)) as session:
            async with session.get(
                _REGISTRY_AUTH_URL,
                params={"service": "registry.docker.io", "scope": f"repository:{repository}:pull"},
            ) as token_response:
                token_response.raise_for_status()
                token = (await token_response.json()).get("token")
            async with session.head(
                f"{_REGISTRY_API}/{repository}/manifests/{digest}",
                headers={"Authorization": f"Bearer {token}", "Accept": OCI_OR_DOCKER_MANIFEST_ACCEPT},
            ) as response:
                if response.status == 404:
                    published = False
                elif response.status == 200:
                    published = True
                else:
                    logger.warning("Executor build lookup for %s got HTTP %s", digest, response.status)
                    return last_answer
    except Exception as exc:
        logger.warning("Executor build lookup for %s failed: %s", digest, exc)
        return last_answer
    _executor_build_cache[digest] = (published, now)
    return published
