from __future__ import annotations

import json
import logging
import re
import shlex
import time
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime

from core.config import settings
from services.default_docker_image_digest_service import fetch_docker_hub_digest
from services.redis_service import CACHED_TEMPLATE_TARGET_TTL_SECONDS, is_same_switch_target

from ..messages import CachedTemplateMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context

logger = logging.getLogger(__name__)

# DAH-2470 — the executor's cache-prefetch loop publishes its own state here, inside the
# executor container. The validator's shell lands in that same container (run.sh starts
# sshd there and compose maps ${SSH_PORT}:22 to it), so this is a plain read.
PREFETCH_STATE_PATH = "/var/lib/lium/cache_prefetch_state.json"
# The writer caps the document at 4 KB. Read a little more so a document from a newer
# executor is still parseable, and refuse anything past that rather than bloat the log.
_PREFETCH_READ_BYTES = 8192
_PREFETCH_MAX_BYTES = 6144
# Enough of a bad file to recognise it, not enough to matter in the log.
_PREFETCH_ERROR_CHARS = 200
# How long the first sighting of a node without its image is remembered. Past it, a node that is
# still uncached reopens the grace only while its executor's first sweep is also incomplete.
_FIRST_UNCACHED_TTL_SECONDS = 30 * 24 * 3600
# The executor's own error, quoted to the provider; the writer already caps it at 500.
_QUOTED_ERROR_CHARS = 300
# A failing NOT_CACHED whose prefetch document names no cause.
_NOT_CACHED_NEXT_STEP = (
    "Run `docker pull {ref}` on the host to see why the executor's pre-pull could not fetch it; "
    "the executor retries on its own."
)

# First match wins, so the "No such image" of an executor that predates the stream-error capture
# is read before the "404"/"not found" it also contains.
_PULL_ERROR_NEXT_STEPS: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("no such image",),
        "The pull ended without the image and the registry's own error was not recorded (older "
        "executor releases drop it): update the executor, then run `docker pull {ref}` on the "
        "host to see it.",
    ),
    (
        ("toomanyrequests", "rate limit"),
        "Docker Hub is rate-limiting this host: log its Docker daemon in to Docker Hub "
        "(`docker login`) or wait for the limit to reset.",
    ),
    (
        ("no space left", "disk quota"),
        "The Docker root is out of space: free disk there; the executor retries on its own.",
    ),
    (
        ("unauthorized", "denied", "forbidden", "403"),
        "The registry refused the pull: check the Docker login and any registry-mirrors entry in "
        "/etc/docker/daemon.json.",
    ),
    (
        ("manifest unknown", "not found", "404"),
        "The registry, or a registry mirror in /etc/docker/daemon.json, does not serve this "
        "digest: remove or fix the mirror.",
    ),
    (
        (
            "timeout",
            "timed out",
            "connection reset",
            "connection refused",
            "unexpected eof",
            "tls",
            "no such host",
            "network is unreachable",
        ),
        "The host could not download from the registry: check its outbound connection to "
        "registry-1.docker.io and production.cloudflare.docker.com.",
    ),
)


def _repo_digests(stdout: str | None, repo: str) -> tuple[str, ...]:
    """Bare sha256 of every RepoDigests entry matching ``repo`` ("repo@sha256:…").

    Strict fail-open: empty/invalid JSON, or no entry whose repo equals ``repo``, returns ().
    Matching by repo avoids a false match against RepoDigests from other repos. One image can
    carry several entries for the same repo (two tags whose manifests differ but share this
    platform's image), listed sorted, so the expected digest is not always the first.
    """
    try:
        entries = json.loads((stdout or "").strip() or "null") or []
    except Exception:
        return ()
    return tuple(sha for name, _, sha in (str(entry).partition("@") for entry in entries) if name == repo and sha)


def _local_digest(digests: tuple[str, ...], expected: str | None) -> str | None:
    """The local digest to judge against ``expected``: it when any entry equals it, else the first."""
    return expected if expected and expected in digests else (digests[0] if digests else None)


@dataclass(frozen=True)
class FreshNodeGrace:
    """Whether a node found without its image is still inside its fresh-node grace.

    Attached to the event with `asdict`, so it serializes like the rest of `what_we_saw`.
    """

    pending: bool
    first_uncached_at: str | None = None
    seconds_since_first_uncached: int | None = None
    grace_seconds: int | None = None
    first_sweep_completed: bool | None = None
    redis_error: str | None = None


@dataclass(frozen=True)
class UpdateGrace:
    """Whether a node is still inside its executor's pre-pull opportunity for the recommended image.

    Attached to the event with `asdict`, like `FreshNodeGrace`.
    """

    pending: bool
    target: str
    first_seen_at: str | None = None
    seconds_since_first_seen: int | None = None
    grace_seconds: int | None = None
    executor_attempted: bool | None = None
    redis_error: str | None = None


def _switch_target(image_ref: str, digest: str | None) -> str:
    return f"{image_ref}@{digest}" if digest else image_ref


def _executor_attempted(
    state: dict | None, image_ref: str, digest: str | None, since: float | None = None
) -> bool | None:
    """Whether the executor's own record shows it was told this image (and digest) and finished a pull
    attempt at it; None when its document can't say.

    A held pull lock is no attempt: the executor retries on its next refresh. With ``since`` (the
    epoch the image last became current), an attempt finished before it is no attempt at this
    window: a tag moved back to an image the executor handled earlier keeps that old record.
    """
    if not isinstance(state, dict) or "unavailable" in state:
        return None
    images = state.get("images")
    if not isinstance(images, dict):
        return None
    record = images.get(image_ref)
    if not isinstance(record, dict):
        return False
    outcome = record.get("last_outcome")
    if not outcome or outcome == "lock_held":
        return False
    if since is not None and _executor_stamp_epoch_seconds(record.get("last_outcome_at")) < since:
        return False
    return digest is None or record.get("expected_digest") == digest


def _executor_stamp_epoch_seconds(stamp: object) -> float:
    """The executor's ``%Y-%m-%dT%H:%M:%SZ`` stamp as epoch seconds; +inf when absent or unreadable,
    so a record that cannot be dated still counts as an attempt, as it did before records were dated."""
    try:
        return datetime.strptime(str(stamp), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).timestamp()
    except ValueError:
        return float("inf")


_PULL_DONE = ("pull_ok", "up_to_date")


def _image_record(state: dict | None, image_ref: str) -> dict:
    """The executor's record of this image, {} when its document has none."""
    images = state.get("images") if isinstance(state, dict) else None
    record = images.get(image_ref) if isinstance(images, dict) else None
    return record if isinstance(record, dict) else {}


def _pull_completed(state: dict | None, image_ref: str, digest: str | None) -> bool:
    """Whether the executor's record shows a finished, successful pull of this image (and digest)."""
    record = _image_record(state, image_ref)
    return record.get("last_outcome") in _PULL_DONE and (digest is None or record.get("expected_digest") == digest)


def _pull_failed(state: dict | None, image_ref: str, digest: str | None) -> bool:
    """Whether the executor's record shows a finished attempt at this digest that did not pull it."""
    record = _image_record(state, image_ref)
    outcome = record.get("last_outcome")
    return bool(digest) and record.get("expected_digest") == digest and outcome not in (*_PULL_DONE, "lock_held", None)


def _verdict(cached: bool, digest_match: bool | None, backend_digest: str | None) -> Msg:
    """The one event template for what the inspect showed; the digest refines the cached axis."""
    if not cached:
        return Msg.NOT_CACHED
    if digest_match is True:
        return Msg.DIGEST_MATCH
    if digest_match is False:
        return Msg.DIGEST_MISMATCH
    # Cached with a backend digest but an unreadable local RepoDigest, or no digest to compare to.
    return Msg.DIGEST_SKIPPED if backend_digest else Msg.CACHED


def _first_sweep_completed(state: dict | None) -> bool | None:
    """Whether the executor's prefetch loop has finished a sweep; None when its document can't say.

    ``first_sweep_ok_at`` is published by newer executors; older ones only have the ``sweep_ok``
    count, which the writer sheds when the document runs over its size cap.
    """
    if not isinstance(state, dict) or "unavailable" in state:
        return None
    counts = state.get("outcome_counts")
    if state.get("first_sweep_ok_at") or (isinstance(counts, dict) and counts.get("sweep_ok")):
        return True
    if "first_sweep_ok_at" in state or isinstance(counts, dict):
        return False
    return None


def _quote(value: object) -> str:
    text = " ".join(str(value).split())
    if len(text) > _QUOTED_ERROR_CHARS:
        text = text[:_QUOTED_ERROR_CHARS] + "…"
    return f'"{text}"'


def _error_mentions(lowered_error: str, needle: str) -> bool:
    # A status code must stand alone: a digest's hex can hold "403" or "404".
    if needle.isdigit():
        return re.search(rf"\b{needle}\b", lowered_error) is not None
    return needle in lowered_error


def _pull_error_next_step(error: str, ref: str) -> str:
    lowered = error.lower()
    for needles, step in _PULL_ERROR_NEXT_STEPS:
        if any(_error_mentions(lowered, needle) for needle in needles):
            return step.format(ref=ref)
    return f"Run `docker pull {ref}` on the host to reproduce it."


def _gib(value: object) -> str:
    return f"{value / 1024**3:.0f} GiB" if isinstance(value, int | float) else "unknown"


def _remediation_from_prefetch_state(
    state: dict | None, image_ref: str, pull_ref: str, cached: bool
) -> str | None:
    """The provider's next step, from what the executor's own prefetch loop recorded.

    None when the document names no specific cause; the template's generic text is used then.
    """
    if not isinstance(state, dict):
        return None
    if "unavailable" in state:
        why = "the image on the host is stale" if cached else "the image is missing"
        return (
            f"The executor published no pre-pull state ({state['unavailable']}): update the "
            f"executor, then run `docker pull {pull_ref}` on the host to see why {why}."
        )
    # The document comes from the provider's host: a wrong shape names no cause, never raises.
    images = state.get("images")
    record = images.get(image_ref) if isinstance(images, dict) else None
    if not isinstance(record, dict):
        record = {}
    pull_error = record.get("last_pull_error")
    if record.get("last_outcome") == "insufficient_disk":
        return (
            f"The executor skipped the pull for lack of disk: it needs "
            f"{_gib(record.get('last_disk_required_bytes'))} free and has "
            f"{_gib(record.get('last_disk_available_bytes'))}. Free space on the Docker root; "
            "the next sweep pulls it."
        )
    # A later up-to-date sweep or disk skip does not clear an older pull error.
    if pull_error and record.get("last_outcome") not in ("pull_ok", "up_to_date"):
        return (
            f"The executor's last pull of {image_ref} failed: {_quote(pull_error)}. "
            f"{_pull_error_next_step(str(pull_error), pull_ref)}"
        )
    loop_outcome = state.get("last_outcome")
    if loop_outcome == "prefetch_disabled_no_backend_url":
        return (
            "The executor's pre-pull is off because COMPUTE_REST_API_URL is not set in its "
            "environment: set it and restart the executor."
        )
    if loop_outcome == "docker_unavailable":
        return (
            f"The executor's pre-pull cannot reach Docker ({_quote(state.get('docker_error'))}): "
            "check that /var/run/docker.sock is mounted into the executor container."
        )
    if loop_outcome == "gpu_unknown":
        return (
            f"The executor's pre-pull cannot read the GPU ({_quote(state.get('gpu_error'))}), so "
            "it does not know which image to pull: check the NVIDIA driver and that the executor "
            "container sees the GPUs."
        )
    if loop_outcome == "backend_no_templates":
        return (
            f"The executor's pre-pull got no image from the backend "
            f"({_quote(state.get('last_backend_error'))}): check that the executor can reach "
            f"{state.get('backend_url') or 'the backend'}."
        )
    if loop_outcome == "loop_error" and state.get("last_loop_error"):
        return f"The executor's pre-pull loop failed: {_quote(state['last_loop_error'])}."
    if not cached and record.get("last_pull_ok_at") and record.get("last_outcome") in (
        "pull_ok",
        "up_to_date",
    ):
        return (
            f"The executor pulled {image_ref} (last at {record['last_pull_ok_at']}) but it is no "
            "longer on the host: something removed it, e.g. `docker image prune -a` or "
            "`docker system prune -a`. Stop pruning it; the executor re-pulls it on its next sweep."
        )
    return None


class CachedTemplateVerificationCheck:
    """Verify the executor has the recommended default image pre-pulled (DAH-2265).

    The executor cache pre-pull (``cache_template_service.py``) keeps the recommended default
    template image warm, and the rental-time DAH-1524 pull-skip turns DOCKER_PULL into a no-op
    when the image is already present. This check resolves the recommended image from the
    backend (the same ``/executors/default-docker-image`` endpoint the executor uses) and
    probes ``docker image inspect`` on the executor. The expected manifest digest comes from
    the per-cycle Docker Hub digest snapshot fetched at job-cycle start (``ctx.config``),
    not the backend response.

    Emits a structured event and publishes ``recommended_image_cached`` /
    ``recommended_image_digest_match`` into ``executor.specs`` via pipeline state.
    It is critical (``fatal``): the two bad signals (image not pre-pulled, or stale content
    under an unchanged tag) return ``passed=False`` so the pipeline halts early, the executor
    scores 0, and the failure reason reaches the provider via ``log_text``. This check sits
    after ``TenantEnforcementCheck`` (the rented short-circuit), so it only ever gates
    *unrented* executors — an active customer rental is never failed by it.

    Fails open on every uncertainty (unknown GPU/driver, backend unreachable, empty
    recommendation, SSH error) by recording a skip and leaving score untouched.

    DAH-2470: on the failure path only, the event also carries ``prefetch_state`` — the
    executor's own record of what its cache-prefetch loop was doing — so the reason a node
    holds a stale image is readable in Grafana without SSHing anywhere. The failure's remediation
    quotes that document: the executor's own pull error and the step it points to.

    A node this validator has only just found without the image is held as PENDING (passed,
    score untouched by this check) while its executor's first pre-pull sweep is still running,
    for at most ``settings.CACHED_TEMPLATE_FRESH_NODE_GRACE_SECONDS`` (see ``_fresh_node_grace``).
    """

    check_id = "executor.validate.cached_template"
    # The DAH-2380 digest rollout is done, so the gate is live: a `passed=False` result
    # (NOT_CACHED / DIGEST_MISMATCH) halts the pipeline and the
    # executor scores 0. Every uncertainty still fails open inside run() (passed=True).
    fatal = True

    async def _read_prefetch_state(self, ctx: Context) -> dict:
        """Read the executor's prefetch-state document (DAH-2470).

        Only ever called on the failure path. Returns a dict either way: every way the
        read can fall short is reported as a distinguishable ``unavailable`` value,
        because absence is itself a finding — an executor too old to write the file,
        a loop that never started, or ``COMPUTE_REST_API_URL`` left unset.

        Never raises, so it can never change ``passed``.
        """
        try:
            result = await ctx.ssh.run(
                f"head -c {_PREFETCH_READ_BYTES} {shlex.quote(PREFETCH_STATE_PATH)}",
                check=False,
            )
        except Exception as exc:
            return {"unavailable": "ssh_read_failed", "error": str(exc)[:_PREFETCH_ERROR_CHARS]}

        if getattr(result, "exit_status", 1) != 0:
            return {"unavailable": "missing"}

        raw = (getattr(result, "stdout", None) or "").strip()
        if not raw:
            return {"unavailable": "empty"}
        if len(raw.encode("utf-8", "replace")) > _PREFETCH_MAX_BYTES:
            return {"unavailable": "oversized", "bytes": len(raw.encode("utf-8", "replace"))}

        try:
            state = json.loads(raw)
        except Exception:
            return {"unavailable": "unparseable", "raw_prefix": raw[:_PREFETCH_ERROR_CHARS]}
        if not isinstance(state, dict):
            return {"unavailable": "unparseable", "raw_prefix": raw[:_PREFETCH_ERROR_CHARS]}
        return state

    async def _fresh_node_grace(self, ctx: Context, prefetch_state: dict) -> FreshNodeGrace | None:
        """Whether a node found without its image is still inside its fresh-node grace.

        The window opens at this validator's first sighting of the node without the image (kept
        in Redis, so the executor cannot move it) and closes CACHED_TEMPLATE_FRESH_NODE_GRACE_SECONDS
        later, or as soon as the executor reports that its first pre-pull sweep completed. An
        executor whose document can't say gets the time bound alone. Never raises: a Redis error
        means no grace, which is the verdict this check gave before the grace existed.
        """
        grace_seconds = settings.CACHED_TEMPLATE_FRESH_NODE_GRACE_SECONDS
        if grace_seconds <= 0:
            return None
        now = time.time()
        try:
            first_uncached = await ctx.services.redis.first_uncached_at(
                ctx.executor.uuid, now, _FIRST_UNCACHED_TTL_SECONDS
            )
        except Exception as exc:
            return FreshNodeGrace(pending=False, redis_error=str(exc)[:_PREFETCH_ERROR_CHARS])
        first_sweep_completed = _first_sweep_completed(prefetch_state)
        elapsed = max(0.0, now - first_uncached)
        return FreshNodeGrace(
            pending=elapsed < grace_seconds and first_sweep_completed is not True,
            first_uncached_at=datetime.fromtimestamp(first_uncached, UTC).isoformat(),
            seconds_since_first_uncached=round(elapsed),
            grace_seconds=grace_seconds,
            first_sweep_completed=first_sweep_completed,
        )

    async def _apply_fresh_node_grace(self, ctx: Context, prefetch_state: dict, what: dict) -> bool:
        """True when the grace holds this NOT_CACHED node as pending; the grace is added to ``what``."""
        grace = await self._fresh_node_grace(ctx, prefetch_state)
        if grace is None:
            return False
        what["fresh_node_grace"] = asdict(grace)
        return grace.pending

    async def _apply_update_grace(
        self,
        ctx: Context,
        image_ref: str,
        digest: str | None,
        registry_read_at: float | None,
        prefetch_state: dict,
        what: dict,
    ) -> bool:
        """True while a node without a new recommended image is inside the switch window.

        A new recommended image (a new tag, or new content pushed under the same tag) reaches every
        executor on its own pre-pull refresh, so no node is judged against it from the first check
        after it is published. The window opens when this validator first judges against the image since it
        last became current (kept in Redis, so the executor cannot move it; a tag moved back opens a new one) and lasts
        CACHED_TEMPLATE_UPDATE_GRACE_SECONDS. A failed pull does not close it early (DAH-7596): the window is the time
        to roll a bad switch back. A Redis error means no window, the verdict before it existed.
        ``registry_read_at`` is set when ``digest`` was read from the registry mid-cycle, replacing the snapshot.
        """
        grace_seconds = settings.CACHED_TEMPLATE_UPDATE_GRACE_SECONDS
        if grace_seconds <= 0:
            return False
        target = _switch_target(image_ref, digest)
        now = time.time()
        try:
            first_seen = await self._switch_window_start(ctx, image_ref, target, registry_read_at, now)
        except Exception as exc:
            grace = UpdateGrace(
                pending=False, target=target, redis_error=str(exc)[:_PREFETCH_ERROR_CHARS]
            )
        else:
            attempted = _executor_attempted(prefetch_state, image_ref, digest, since=first_seen)
            elapsed = max(0.0, now - first_seen)
            grace = UpdateGrace(
                pending=elapsed < grace_seconds,
                target=target,
                first_seen_at=datetime.fromtimestamp(first_seen, UTC).isoformat(),
                seconds_since_first_seen=round(elapsed),
                grace_seconds=grace_seconds,
                executor_attempted=attempted,
            )
        what["update_grace"] = asdict(grace)
        return grace.pending

    async def _switch_window_start(
        self, ctx: Context, image_ref: str, target: str, registry_read_at: float | None, now: float
    ) -> float:
        """When the switch window for `target` started. Cycle setup writes the window once per image, so the
        common case is a plain read; a check writes only for a missing key or a newer registry read mid-cycle."""
        redis = ctx.services.redis
        held = await redis.held_target_since(image_ref)
        if held is not None and is_same_switch_target(image_ref, held.target, target):
            if registry_read_at is None or registry_read_at <= held.observed_at:
                return held.since
            # a newer read of the same image is recorded, so a slower check with an older read loses to it
            try:
                return await redis.target_current_since(
                    image_ref, target, now, CACHED_TEMPLATE_TARGET_TTL_SECONDS, registry_read_at
                )
            except Exception:
                return held.since  # the window is known; only its record failed
        if held is None or registry_read_at is not None:
            observed_at = 0.0 if registry_read_at is None else registry_read_at  # 0.0: age unknown, any read wins
            return await redis.target_current_since(
                image_ref, target, now, CACHED_TEMPLATE_TARGET_TTL_SECONDS, observed_at
            )
        return now  # judged on the cycle snapshot, older than the change another check read mid-cycle

    async def _start_window_for_a_change_seen_mid_cycle(
        self, ctx: Context, image_ref: str, digest: str | None, registry_read_at: float
    ) -> None:
        """A passing node showed the registry moved past the cycle snapshot: start that window now, once."""
        try:
            await self._switch_window_start(
                ctx, image_ref, _switch_target(image_ref, digest), registry_read_at, time.time()
            )
        except Exception:
            pass  # the next failing check or cycle setup writes it

    async def run(self, ctx: Context) -> CheckResult:
        gpu_model = ctx.state.gpu_model
        driver_version = str((ctx.state.specs or {}).get("gpu", {}).get("driver") or "")

        if not gpu_model or not driver_version:
            event = render_message(
                Msg.SKIPPED,
                ctx=ctx,
                check_id=self.check_id,
                what={
                    "reason": "missing gpu_model or driver_version",
                    "gpu_model": gpu_model,
                    "driver_version": driver_version,
                },
            )
            return CheckResult(passed=True, event=event)

        # Backend client already fails open to None on any error/non-200; the try/except
        # is belt-and-suspenders so an unexpected raise can never break the pipeline.
        try:
            images = await ctx.services.backend.get_default_docker_image(gpu_model, driver_version)
            backend_error = None
        except Exception as exc:
            images = None
            backend_error = str(exc)

        if not images:
            event = render_message(
                Msg.SKIPPED,
                ctx=ctx,
                check_id=self.check_id,
                what={
                    "reason": "no recommended image from backend",
                    "gpu_model": gpu_model,
                    "driver_version": driver_version,
                    "backend_error": backend_error,
                },
            )
            return CheckResult(passed=True, event=event)

        # The top entry is the primary recommended image that default-template rentals
        # request — the same image the executor pre-pull warms first.
        image_ref = images[0].image_ref
        docker_image = images[0].docker_image
        # Bare manifest digest the validator fetched from Docker Hub for this image, if any.
        backend_digest = ctx.config.default_docker_image_digests.get(image_ref)

        inspect_cmd = (
            '/usr/bin/docker image inspect --format "{{json .RepoDigests}}" '
            + shlex.quote(image_ref)
        )
        try:
            inspect = await ctx.ssh.run(inspect_cmd, check=False)
        except Exception as exc:
            event = render_message(
                Msg.SKIPPED,
                ctx=ctx,
                check_id=self.check_id,
                what={
                    "reason": "docker image inspect failed",
                    "recommended_image": image_ref,
                    "error": str(exc),
                },
            )
            return CheckResult(passed=True, event=event)

        cached = inspect.exit_status == 0
        first_inspect_miss = None
        if not cached:
            # One failed inspect is not proof the image is gone: a node seen with it before and
            # after was zeroed on a single miss. Look again, and keep what the miss said.
            stderr = str(getattr(inspect, "stderr", "") or "")[:_PREFETCH_ERROR_CHARS]
            first_inspect_miss = {"exit_status": inspect.exit_status, "stderr": stderr}
            try:
                inspect = await ctx.ssh.run(inspect_cmd, check=False)
            except Exception:
                pass  # the first miss stands
            cached = inspect.exit_status == 0
        # Local RepoDigests for THIS repo (strict fail-open: any parse/lookup miss → none).
        local_digests = _repo_digests(getattr(inspect, "stdout", None), docker_image) if cached else ()
        local_digest = _local_digest(local_digests, backend_digest)

        digest_match: bool | None = None
        if cached and backend_digest and local_digest:
            digest_match = local_digest == backend_digest
        snapshot_digest = None
        registry_read_at: float | None = None
        unconfirmed_digest = None
        prefetch_state: dict | None = None
        if digest_match is False:
            # The snapshot is read once at cycle start; a node that pulled a newer push since then holds
            # the current content. A mismatch is judged only against what the tag serves now: with no
            # answer it is unconfirmed (fails open like every other uncertainty in this check), unless
            # the executor's own record shows it tried the snapshot digest and failed.
            read_at = time.time()
            live_digest = await fetch_docker_hub_digest(image_ref)
            if not live_digest:
                prefetch_state = await self._read_prefetch_state(ctx)
                if not _pull_failed(prefetch_state, image_ref, backend_digest):
                    unconfirmed_digest, digest_match = backend_digest, None
            else:
                registry_read_at = read_at  # newer than the snapshot even when it agrees (a change rolled back)
                if live_digest != backend_digest:
                    snapshot_digest, backend_digest = backend_digest, live_digest
                    local_digest = _local_digest(local_digests, backend_digest)
                    digest_match = local_digest == backend_digest

        # One CheckResult event: surface the most specific signal; recommended_image_cached is still
        # published independently below.
        template = _verdict(cached, digest_match, backend_digest)

        # DAH-2265: the two "bad" signals — image not pre-pulled (NOT_CACHED) or stale content
        # under an unchanged tag (DIGEST_MISMATCH) — fail verification early, so the executor
        # scores 0 and the reason reaches the provider via log_text (the pipeline surfaces the
        # last event). On every fail-open None path above the check stays advisory: passed=True,
        # score untouched. The cached/digest signals are published to specs either way.
        should_fail = template in (Msg.NOT_CACHED, Msg.DIGEST_MISMATCH)

        what = {
            "recommended_image": image_ref,
            "cached": cached,
            "digest_match": digest_match,
            "backend_digest": backend_digest,
            "local_digest": local_digest,
            "gpu_model": gpu_model,
            "driver_version": driver_version,
            "after_cutoff": True,  # kept on the wire; the date cutoff has passed and is gone
        }
        if first_inspect_miss:
            what["first_inspect_miss"] = first_inspect_miss
        if snapshot_digest:
            what["snapshot_digest"] = snapshot_digest
        if unconfirmed_digest:
            what["digest_unconfirmed"] = unconfirmed_digest
        # DAH-2470: when we are about to zero this node, also carry what the executor's
        # own prefetch loop was doing at the time, so a reader can tell a provider-side
        # cause (registry rate-limits, disk, network) from ours (loop gave up, never
        # retried). Only on the failure path — a handful of nodes per cycle — so healthy
        # nodes add neither an SSH round trip nor log volume.
        remediation: str | None = None
        if should_fail:
            if prefetch_state is None:
                prefetch_state = await self._read_prefetch_state(ctx)
            what["prefetch_state"] = prefetch_state
            pulled = _image_record(prefetch_state, image_ref).get("expected_digest")
            if pulled and pulled != backend_digest:
                # The executor was told another digest than the one resolved above: resolve the tag again.
                read_at = time.time()
                live_digest = await fetch_docker_hub_digest(image_ref)
                if live_digest and live_digest != backend_digest:
                    snapshot_digest, backend_digest = snapshot_digest or backend_digest, live_digest
                    registry_read_at = read_at
                    local_digest = _local_digest(local_digests, backend_digest)
                    digest_match = local_digest == backend_digest if local_digest else None
                    template = _verdict(cached, digest_match, backend_digest)
                    should_fail = template in (Msg.NOT_CACHED, Msg.DIGEST_MISMATCH)
                    what.update(
                        backend_digest=backend_digest,
                        digest_match=digest_match,
                        snapshot_digest=snapshot_digest,
                        local_digest=local_digest,
                    )
            if should_fail and _pull_completed(prefetch_state, image_ref, backend_digest):
                # The pull can finish between the inspect above and this read: judge what the node holds now.
                try:
                    fresh = await ctx.ssh.run(inspect_cmd, check=False)
                except Exception:
                    fresh = None  # the first inspect stands
                if fresh is not None and fresh.exit_status == 0:
                    what["inspect_before_pull"] = {"cached": cached, "local_digest": local_digest}
                    cached = True
                    local_digests = _repo_digests(getattr(fresh, "stdout", None), docker_image)
                    local_digest = _local_digest(local_digests, backend_digest)
                    digest_match = (
                        local_digest == backend_digest if backend_digest and local_digest else None
                    )
                    template = _verdict(cached, digest_match, backend_digest)
                    should_fail = template in (Msg.NOT_CACHED, Msg.DIGEST_MISMATCH)
                    what.update(cached=cached, local_digest=local_digest, digest_match=digest_match)
            if template == Msg.NOT_CACHED and await self._apply_fresh_node_grace(
                ctx, prefetch_state, what
            ):
                template = Msg.PENDING
                should_fail = False
            elif should_fail and await self._apply_update_grace(
                ctx, image_ref, backend_digest, registry_read_at, prefetch_state, what
            ):
                template = Msg.UPDATE_PENDING
                should_fail = False
            if should_fail:
                pull_ref = f"{docker_image}@{backend_digest}" if backend_digest else image_ref
                remediation = _remediation_from_prefetch_state(
                    prefetch_state, image_ref, pull_ref, cached
                )
                if remediation is None and template == Msg.NOT_CACHED:
                    remediation = _NOT_CACHED_NEXT_STEP.format(ref=pull_ref)

        if registry_read_at is not None and not should_fail and template != Msg.UPDATE_PENDING:
            await self._start_window_for_a_change_seen_mid_cycle(ctx, image_ref, backend_digest, registry_read_at)

        event = render_message(
            template,
            ctx=ctx,
            check_id=self.check_id,
            severity="error" if should_fail else None,
            impact=(
                "Score set to 0 — recommended default image must be pre-pulled and current"
                if should_fail
                else None
            ),
            remediation=remediation,
            what=what,
        )
        return CheckResult(
            passed=not should_fail,
            event=event,
            updates={
                "state": replace(
                    ctx.state,
                    recommended_image_cached=cached,
                    recommended_image_digest_match=digest_match,
                    recommended_image_update_pending=template == Msg.UPDATE_PENDING,
                )
            },
        )
