"""DAH-2265 — CachedTemplateVerificationCheck.

Verifies the executor has the recommended default image pre-pulled, publishing the
result to executor.specs (via pipeline state) and a structured event. The two bad signals
(not cached, stale digest) fail verification. It must fail open on every uncertainty.
"""

import asyncio
import json
import time
from unittest.mock import AsyncMock, Mock

import pytest
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis

from core.config import settings
from neurons.validators.src.services.task.checks.cached_template_verification import (
    CachedTemplateVerificationCheck,
    _remediation_from_prefetch_state,
)
from services.redis_service import RedisService
from neurons.validators.src.services.task.messages import CachedTemplateMessages as Msg

from protocol.vc_protocol.compute_requests import DefaultDockerImage
from tests.helpers import build_context_config, build_services, build_state

_IMAGE = DefaultDockerImage(
    docker_image="daturaai/torch", docker_image_tag="2.4.0", docker_image_size=12_000_000_000
)
_IMAGE_REF = "daturaai/torch:2.4.0"
_IMAGE_DIGEST = "sha256:aaa"
_LOCAL_MATCH = '["daturaai/torch@sha256:aaa"]'
_LOCAL_MISMATCH = '["daturaai/torch@sha256:bbb"]'
_LOCAL_EXPECTED_SECOND = '["daturaai/torch@sha256:000","daturaai/torch@sha256:aaa"]'
_GPU = "NVIDIA H200"
_DRIVER = "580.95.05"
_SPECS = {"gpu": {"driver": _DRIVER}}


def _backend(images=None, raises=False):
    backend = Mock()
    if raises:
        backend.get_default_docker_image = AsyncMock(side_effect=RuntimeError("boom"))
    else:
        backend.get_default_docker_image = AsyncMock(return_value=images)
    return backend


def _ssh(exit_status=0, stdout="", raises=False):
    # stdout is always a real str (M5): the check does `(inspect.stdout or "").strip()`, so a
    # bare Mock attribute would corrupt the parse rather than fail open deterministically.
    ssh = AsyncMock()
    if raises:
        ssh.run = AsyncMock(side_effect=RuntimeError("ssh down"))
    else:
        ssh.run = AsyncMock(return_value=Mock(exit_status=exit_status, stdout=stdout))
    return ssh


def _result(exit_status=0, stdout=""):
    return Mock(exit_status=exit_status, stdout=stdout)


def _ssh_seq(*results):
    """SSH whose successive ``run`` calls return the given results in order.

    DAH-2470 makes a second call on the failure path (the prefetch-state read), so these
    tests need to answer the two calls differently. An Exception instance is raised.
    """
    ssh = AsyncMock()
    ssh.run = AsyncMock(side_effect=list(results))
    return ssh


def _services(backend_images):
    return build_services(backend=_backend(images=backend_images))


def _config_with_digests(digest_map: dict[str, str]):
    # DAH-2380: the validator's Docker Hub digest snapshot now lives on ctx.config
    # (a per-cycle dict), not on ctx.services.
    return build_context_config(default_docker_image_digests=digest_map)


@pytest.fixture(autouse=True)
def live_digest(monkeypatch):
    """What the registry serves for the tag right now; by default it confirms the snapshot, None = no answer."""
    served = {"digest": _IMAGE_DIGEST}

    async def fetch(image_ref):
        value = served["digest"]
        return value.pop(0) if isinstance(value, list) else value  # a list: one answer per lookup

    monkeypatch.setitem(CachedTemplateVerificationCheck.run.__globals__, "fetch_docker_hub_digest", fetch)
    return served


def test_check_is_fatal():
    # The gate is live: a passed=False result on/after the cutoff halts the pipeline (score 0).
    assert CachedTemplateVerificationCheck.fatal is True


@pytest.mark.asyncio
async def test_image_cached_publishes_true(context_factory):
    backend = _backend(images=[_IMAGE])
    ssh = _ssh(exit_status=0)
    ctx = context_factory(
        services=build_services(backend=backend),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=ssh,
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.CACHED.reason
    assert result.event.what_we_saw["cached"] is True
    assert result.event.what_we_saw["recommended_image"] == "daturaai/torch:2.4.0"
    assert result.updates["state"].recommended_image_cached is True
    # The probe used a read-only, fail-open inspect.
    cmd = ssh.run.await_args.args[0]
    assert "docker image inspect" in cmd
    assert ssh.run.await_args.kwargs["check"] is False
    backend.get_default_docker_image.assert_awaited_once_with(_GPU, _DRIVER)


@pytest.mark.asyncio
async def test_image_not_cached_publishes_false(context_factory):
    ctx = context_factory(
        services=build_services(backend=_backend(images=[_IMAGE])),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh(exit_status=1),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.NOT_CACHED.reason
    assert result.event.what_we_saw["cached"] is False
    assert result.updates["state"].recommended_image_cached is False


@pytest.mark.asyncio
async def test_skips_when_gpu_model_missing(context_factory):
    backend = _backend(images=[_IMAGE])
    ctx = context_factory(
        services=build_services(backend=backend),
        state=build_state(gpu_model=None, specs=_SPECS),
        ssh=_ssh(),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.SKIPPED.reason
    assert "state" not in result.updates
    backend.get_default_docker_image.assert_not_awaited()


@pytest.mark.asyncio
async def test_skips_when_driver_missing(context_factory):
    ctx = context_factory(
        services=build_services(backend=_backend(images=[_IMAGE])),
        state=build_state(gpu_model=_GPU, specs={"gpu": {}}),
        ssh=_ssh(),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.SKIPPED.reason
    assert "state" not in result.updates


@pytest.mark.asyncio
async def test_skips_when_backend_returns_nothing(context_factory):
    ssh = _ssh()
    ctx = context_factory(
        services=build_services(backend=_backend(images=None)),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=ssh,
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.SKIPPED.reason
    assert "state" not in result.updates
    # No recommended image → never probe the executor.
    ssh.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_fails_open_when_backend_raises(context_factory):
    ctx = context_factory(
        services=build_services(backend=_backend(raises=True)),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh(),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.SKIPPED.reason
    assert "state" not in result.updates


@pytest.mark.asyncio
async def test_fails_open_when_inspect_raises(context_factory):
    ctx = context_factory(
        services=build_services(backend=_backend(images=[_IMAGE])),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh(raises=True),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.SKIPPED.reason
    assert "state" not in result.updates


# --- DAH-2265 digest verification (advisory, strict fail-open) ----------------------------


@pytest.mark.asyncio
async def test_digest_match_publishes_true(context_factory):
    # Branch 4: cached + local RepoDigest == validator digest cache → match True.
    ssh = _ssh(exit_status=0, stdout=_LOCAL_MATCH)
    ctx = context_factory(
        services=_services([_IMAGE]),
        config=_config_with_digests({_IMAGE_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=ssh,
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.DIGEST_MATCH.reason
    assert result.updates["state"].recommended_image_cached is True
    assert result.updates["state"].recommended_image_digest_match is True
    # The probe now reads RepoDigests (not just exit status) and stays read-only/fail-open.
    cmd = ssh.run.await_args.args[0]
    assert "--format" in cmd
    assert "RepoDigests" in cmd
    assert ssh.run.await_args.kwargs["check"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stdout",
    ['["daturaai/torch@sha256:aaa","daturaai/torch@sha256:fff"]', _LOCAL_EXPECTED_SECOND],
    ids=["expected-first", "expected-second"],
)
async def test_digest_matches_when_any_repo_digest_is_the_expected_one(context_factory, stdout):
    # Two tags of one repo whose manifests share this platform's image give the image one entry per
    # manifest, sorted: the expected digest may be either one.
    ctx = context_factory(
        services=_services([_IMAGE]),
        config=_config_with_digests({_IMAGE_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh(exit_status=0, stdout=stdout),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.DIGEST_MATCH.reason
    assert result.event.what_we_saw["local_digest"] == _IMAGE_DIGEST
    assert result.updates["state"].recommended_image_digest_match is True


@pytest.mark.asyncio
async def test_digest_mismatch_when_no_repo_digest_is_the_expected_one(context_factory):
    ctx = context_factory(
        services=_services([_IMAGE]),
        config=_config_with_digests({_IMAGE_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh(exit_status=0, stdout='["daturaai/torch@sha256:000","daturaai/torch@sha256:bbb"]'),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.DIGEST_MISMATCH.reason
    assert result.event.what_we_saw["local_digest"] == "sha256:000"


@pytest.mark.asyncio
async def test_digest_mismatch_publishes_false(context_factory):
    # Branch 5: cached + local RepoDigest != validator digest cache → match False (stale content).
    ctx = context_factory(
        services=_services([_IMAGE]),
        config=_config_with_digests({_IMAGE_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh(exit_status=0, stdout=_LOCAL_MISMATCH),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.DIGEST_MISMATCH.reason
    assert result.updates["state"].recommended_image_cached is True
    assert result.updates["state"].recommended_image_digest_match is False


@pytest.mark.asyncio
async def test_digest_match_uses_validator_digest_cache(context_factory):
    ctx = context_factory(
        services=_services([_IMAGE]),
        config=_config_with_digests({_IMAGE_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh(exit_status=0, stdout=_LOCAL_MATCH),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.event.reason_code == Msg.DIGEST_MATCH.reason
    assert result.updates["state"].recommended_image_digest_match is True


@pytest.mark.asyncio
async def test_digest_none_when_validator_digest_missing(context_factory):
    # Branch 2: cached, but the validator digest cache has no entry → match None, cached stays True.
    ctx = context_factory(
        services=build_services(backend=_backend(images=[_IMAGE])),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh(exit_status=0, stdout=_LOCAL_MATCH),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.event.reason_code == Msg.CACHED.reason
    assert result.updates["state"].recommended_image_cached is True
    assert result.updates["state"].recommended_image_digest_match is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stdout",
    [
        "[]",  # no RepoDigests (locally built / docker-loaded image)
        '["other/repo@sha256:zzz"]',  # different repo, different sha
        '["other/repo@sha256:aaa"]',  # M5 danger: different repo, SAME sha → must NOT match
    ],
)
async def test_digest_none_when_no_repo_match(context_factory, stdout):
    # Branch 3: cached + backend digest set, but no RepoDigest for THIS repo → match None.
    ctx = context_factory(
        services=_services([_IMAGE]),
        config=_config_with_digests({_IMAGE_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh(exit_status=0, stdout=stdout),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.DIGEST_SKIPPED.reason
    assert result.updates["state"].recommended_image_cached is True
    assert result.updates["state"].recommended_image_digest_match is None


@pytest.mark.asyncio
async def test_digest_fails_open_on_unparseable_stdout(context_factory):
    # Branch 3 variant: cached + backend digest set, RepoDigests JSON is garbage → match None,
    # never raises.
    ctx = context_factory(
        services=_services([_IMAGE]),
        config=_config_with_digests({_IMAGE_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh(exit_status=0, stdout="not json at all"),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.DIGEST_SKIPPED.reason
    assert result.updates["state"].recommended_image_digest_match is None


# --- DAH-2265 cutoff enforcement (critical on/after the cutoff) --------------------------


@pytest.mark.asyncio
async def test_not_cached_fails_after_cutoff(context_factory, monkeypatch):
    # Image not pre-pulled + after cutoff → fatal fail. The reason rides the event (and thus
    # log_text → provider), the cached signal is still published to specs.
    ctx = context_factory(
        services=build_services(backend=_backend(images=[_IMAGE])),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh(exit_status=1),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.NOT_CACHED.reason
    assert result.event.severity == "error"
    assert result.updates["state"].recommended_image_cached is False


@pytest.mark.asyncio
async def test_digest_mismatch_fails_after_cutoff(context_factory, monkeypatch):
    # Stale content under the same tag + after cutoff → fatal fail.
    ctx = context_factory(
        services=_services([_IMAGE]),
        config=_config_with_digests({_IMAGE_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh(exit_status=0, stdout=_LOCAL_MISMATCH),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.DIGEST_MISMATCH.reason
    assert result.event.severity == "error"
    assert result.updates["state"].recommended_image_cached is True
    assert result.updates["state"].recommended_image_digest_match is False


@pytest.mark.asyncio
async def test_cached_passes_after_cutoff(context_factory, monkeypatch):
    # Pre-pulled, no backend digest to compare → CACHED, never a fatal fail.
    ctx = context_factory(
        services=build_services(backend=_backend(images=[_IMAGE])),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh(exit_status=0),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.CACHED.reason


@pytest.mark.asyncio
async def test_digest_match_passes_after_cutoff(context_factory, monkeypatch):
    ctx = context_factory(
        services=_services([_IMAGE]),
        config=_config_with_digests({_IMAGE_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh(exit_status=0, stdout=_LOCAL_MATCH),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.DIGEST_MATCH.reason


@pytest.mark.asyncio
async def test_uncertainty_fails_open_after_cutoff(context_factory, monkeypatch):
    # No recommended image from backend → SKIPPED, stays advisory even after the cutoff.
    ssh = _ssh()
    ctx = context_factory(
        services=build_services(backend=_backend(images=None)),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=ssh,
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.SKIPPED.reason
    ssh.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_digest_skipped_passes_after_cutoff(context_factory, monkeypatch):
    # Cached but RepoDigest unreadable for this repo → DIGEST_SKIPPED, never a fatal fail.
    ctx = context_factory(
        services=_services([_IMAGE]),
        config=_config_with_digests({_IMAGE_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh(exit_status=0, stdout="[]"),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.DIGEST_SKIPPED.reason


# --- DAH-2470 prefetch-state passthrough --------------------------------------------------
#
# When this check zeroes a node it also carries the executor's own record of what its
# cache-prefetch loop was doing, so a reader can tell a provider-side cause from ours. The
# read happens on the failure path only, and can never change the verdict.

_PREFETCH_STATE = json.dumps(
    {
        "schema_version": 1,
        "executor_version": "4.0.3",
        "sweep_count": 208,
        "images": {
            _IMAGE_REF: {
                "last_outcome": "remote_digest_unreadable",
                "last_error": "429 Client Error: Too Many Requests",
                "outcome_counts": {"remote_digest_unreadable": 208},
            }
        },
    }
)


def _failing_ctx(context_factory, monkeypatch, ssh):
    """Context that lands on DIGEST_MISMATCH after the cutoff — i.e. the node is zeroed."""
    return context_factory(
        services=_services([_IMAGE]),
        config=_config_with_digests({_IMAGE_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=ssh,
    )


@pytest.mark.asyncio
async def test_prefetch_state_attached_on_failure(context_factory, monkeypatch):
    ssh = _ssh_seq(_result(stdout=_LOCAL_MISMATCH), _result(stdout=_PREFETCH_STATE))
    ctx = _failing_ctx(context_factory, monkeypatch, ssh)

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is False
    state = result.event.what_we_saw["prefetch_state"]
    assert state["sweep_count"] == 208
    assert state["images"][_IMAGE_REF]["last_outcome"] == "remote_digest_unreadable"
    # Read from the executor container, over the connection the check already holds.
    assert "/var/lib/lium/cache_prefetch_state.json" in ssh.run.await_args.args[0]
    assert ssh.run.await_args.kwargs["check"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state_result", "expected"),
    [
        (_result(exit_status=1), "missing"),
        (_result(stdout="   "), "empty"),
        (_result(stdout="{not json"), "unparseable"),
        (_result(stdout='"a string, not an object"'), "unparseable"),
        (_result(stdout="x" * 9000), "oversized"),
        (RuntimeError("connection closed"), "ssh_read_failed"),
    ],
)
async def test_prefetch_state_absence_is_itself_a_finding(
    context_factory, monkeypatch, state_result, expected
):
    # Each way the read can fall short must be distinguishable: an executor too old to
    # write the file reads differently from one whose loop crashed.
    ssh = _ssh_seq(_result(stdout=_LOCAL_MISMATCH), state_result)
    ctx = _failing_ctx(context_factory, monkeypatch, ssh)

    result = await CachedTemplateVerificationCheck().run(ctx)

    # The verdict is decided before the read and is never touched by it.
    assert result.passed is False
    assert result.event.reason_code == Msg.DIGEST_MISMATCH.reason
    assert result.event.what_we_saw["prefetch_state"]["unavailable"] == expected


@pytest.mark.asyncio
async def test_healthy_node_issues_no_extra_ssh_call(context_factory, monkeypatch):
    # Roughly three quarters of checked nodes pass. None of them may pay for this.
    ssh = _ssh_seq(_result(stdout=_LOCAL_MATCH))
    ctx = context_factory(
        services=_services([_IMAGE]),
        config=_config_with_digests({_IMAGE_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=ssh,
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert ssh.run.await_count == 1
    assert "prefetch_state" not in result.event.what_we_saw


@pytest.mark.asyncio
async def test_a_failed_inspect_is_looked_at_again_before_the_node_is_zeroed(
    context_factory, monkeypatch
):
    stderr = "Error response from daemon: context deadline exceeded"
    miss = Mock(exit_status=1, stdout="", stderr=stderr)
    ssh = _ssh_seq(miss, _result(stdout=_LOCAL_MATCH))
    ctx = context_factory(
        services=_services([_IMAGE]),
        config=_config_with_digests({_IMAGE_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=ssh,
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.DIGEST_MATCH.reason
    assert ssh.run.await_count == 2
    assert result.event.what_we_saw["first_inspect_miss"] == {"exit_status": 1, "stderr": stderr}


# --- fresh-node grace and the remediation quote ------------------------------------------
#
# A new node was verified 5 s after it was added, while its executor's first pinned pull of a
# multi-GB image had just failed and the loop was backing off; it was zeroed on NOT_CACHED and
# passed a batch later. A node this validator has just found without the image is held as
# PENDING until the executor's first sweep completes or the grace ends; after that it fails as
# before, and the remediation quotes the executor's own pull error.

_PULL_ERROR = "Get https://registry-1.docker.io/v2/: net/http: TLS handshake timeout"


def _prefetch_doc(
    *,
    first_sweep_ok_at=None,
    pull_error=_PULL_ERROR,
    last_outcome="loop_error",
    expected_digest=_IMAGE_DIGEST,
    image_ref=_IMAGE_REF,
):
    # By default the executor was told the image the validator judges and finished an attempt at it.
    return json.dumps(
        {
            "schema_version": 1,
            "sweep_count": 1,
            "last_outcome": last_outcome,
            "outcome_counts": {last_outcome: 1},
            "first_sweep_ok_at": first_sweep_ok_at,
            "images": {
                image_ref: {
                    "last_outcome": "pull_failed" if pull_error else "up_to_date",
                    "last_pull_error": pull_error,
                    "expected_digest": expected_digest,
                }
            },
        }
    )


def _fake_redis_service():
    service = RedisService.__new__(RedisService)
    service.redis = FakeRedis(server=FakeServer())
    service.lock = asyncio.Lock()
    return service


def _uncached_ctx(context_factory, monkeypatch, redis, prefetch_doc, *, digests=None):
    return context_factory(
        services=build_services(backend=_backend(images=[_IMAGE]), redis=redis),
        config=_config_with_digests(digests or {}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh_seq(_result(exit_status=1), _result(exit_status=1), _result(stdout=prefetch_doc)),
    )


@pytest.mark.asyncio
async def test_fresh_node_is_pending_inside_the_grace(context_factory, monkeypatch):
    redis = _fake_redis_service()
    ctx = _uncached_ctx(context_factory, monkeypatch, redis, _prefetch_doc())

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.PENDING.reason
    assert result.event.severity == "info"
    grace = result.event.what_we_saw["fresh_node_grace"]
    assert grace["pending"] is True
    assert grace["first_sweep_completed"] is False
    assert grace["seconds_since_first_uncached"] < 5
    # Still published as not cached: the grace changes the verdict, not the observation.
    assert result.updates["state"].recommended_image_cached is False


@pytest.mark.asyncio
async def test_uncached_node_fails_once_the_grace_has_passed(context_factory, monkeypatch):
    redis = _fake_redis_service()
    ctx = _uncached_ctx(context_factory, monkeypatch, redis, _prefetch_doc())
    first_seen = time.time() - settings.CACHED_TEMPLATE_FRESH_NODE_GRACE_SECONDS - 60
    await redis.redis.set(f"cached_template_first_uncached:{ctx.executor.uuid}", repr(first_seen))

    await _no_image_switch_in_progress(ctx)
    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.NOT_CACHED.reason
    assert result.event.severity == "error"
    assert result.event.what_we_saw["fresh_node_grace"]["pending"] is False


@pytest.mark.asyncio
async def test_grace_window_is_kept_from_the_first_sighting(context_factory, monkeypatch):
    # A second cycle inside the window reads the first sighting, not its own clock: an executor
    # cannot move the window, and a node that stays uncached is failed once it closes.
    redis = _fake_redis_service()
    ctx = _uncached_ctx(context_factory, monkeypatch, redis, _prefetch_doc())
    first = await redis.first_uncached_at(ctx.executor.uuid, 1_000.0, 3600)
    again = await redis.first_uncached_at(ctx.executor.uuid, 2_000.0, 3600)

    assert first == again == 1_000.0


@pytest.mark.asyncio
async def test_fresh_node_fails_once_its_first_sweep_completed(context_factory, monkeypatch):
    # The executor finished a sweep and the image is still missing: nothing is in flight, so the
    # grace has nothing to wait for.
    redis = _fake_redis_service()
    doc = _prefetch_doc(first_sweep_ok_at="2026-09-20T10:00:00Z", last_outcome="sweep_ok")
    ctx = _uncached_ctx(context_factory, monkeypatch, redis, doc)

    await _no_image_switch_in_progress(ctx)
    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.NOT_CACHED.reason
    grace = result.event.what_we_saw["fresh_node_grace"]
    assert grace == {**grace, "pending": False, "first_sweep_completed": True}


@pytest.mark.asyncio
async def test_older_executor_counts_a_sweep_ok_as_the_first_sweep(context_factory, monkeypatch):
    redis = _fake_redis_service()
    doc = json.loads(_prefetch_doc(last_outcome="sweep_ok"))
    del doc["first_sweep_ok_at"]
    ctx = _uncached_ctx(context_factory, monkeypatch, redis, json.dumps(doc))

    await _no_image_switch_in_progress(ctx)
    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.what_we_saw["fresh_node_grace"]["first_sweep_completed"] is True


@pytest.mark.asyncio
async def test_redis_error_means_no_grace(context_factory, monkeypatch):
    redis = Mock()
    redis.first_uncached_at = AsyncMock(side_effect=RuntimeError("redis down"))
    ctx = _uncached_ctx(context_factory, monkeypatch, redis, _prefetch_doc())

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.NOT_CACHED.reason
    assert "redis down" in result.event.what_we_saw["fresh_node_grace"]["redis_error"]


@pytest.mark.asyncio
async def test_grace_disabled_fails_a_fresh_node(context_factory, monkeypatch):
    monkeypatch.setattr(settings, "CACHED_TEMPLATE_FRESH_NODE_GRACE_SECONDS", 0)
    ctx = _uncached_ctx(context_factory, monkeypatch, _fake_redis_service(), _prefetch_doc())

    await _no_image_switch_in_progress(ctx)
    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is False
    assert "fresh_node_grace" not in result.event.what_we_saw


@pytest.mark.asyncio
async def test_pending_without_a_prefetch_document_says_only_the_time_bound_applies(
    context_factory, monkeypatch
):
    ctx = _uncached_ctx(context_factory, monkeypatch, _fake_redis_service(), "")

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.event.reason_code == Msg.PENDING.reason
    assert result.event.what_we_saw["fresh_node_grace"]["first_sweep_completed"] is None
    assert "may still be fetching" in result.event.remediation
    assert "does not report its pre-pull state" in result.event.remediation


@pytest.mark.asyncio
async def test_not_cached_with_no_named_cause_names_the_image_to_pull(context_factory, monkeypatch, live_digest):
    live_digest["digest"] = None
    doc = _prefetch_doc(
        first_sweep_ok_at="2026-09-20T10:00:00Z", pull_error=None, last_outcome="sweep_ok"
    )
    ctx = _uncached_ctx(context_factory, monkeypatch, _fake_redis_service(), doc)

    await _no_image_switch_in_progress(ctx)
    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is False
    assert f"docker pull {_IMAGE_REF}`" in result.event.remediation
    assert "<image>" not in result.event.remediation


@pytest.mark.asyncio
async def test_not_cached_with_no_named_cause_names_the_pinned_image_to_pull(
    context_factory, monkeypatch
):
    doc = _prefetch_doc(
        first_sweep_ok_at="2026-09-20T10:00:00Z", pull_error=None, last_outcome="sweep_ok"
    )
    ctx = _uncached_ctx(
        context_factory,
        monkeypatch,
        _fake_redis_service(),
        doc,
        digests={_IMAGE_REF: _IMAGE_DIGEST},
    )

    await _no_image_switch_in_progress(ctx)
    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is False
    assert "docker pull daturaai/torch@sha256:aaa`" in result.event.remediation


def _mismatch_ctx(context_factory, monkeypatch, prefetch_read):
    return context_factory(
        services=build_services(backend=_backend(images=[_IMAGE]), redis=_fake_redis_service()),
        config=_config_with_digests({_IMAGE_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh_seq(_result(stdout=_LOCAL_MISMATCH), prefetch_read),
    )


async def _no_image_switch_in_progress(ctx):
    """The recommended image became current long ago, so the switch window is closed."""
    digest = ctx.config.default_docker_image_digests.get(_IMAGE_REF)
    await _seen_long_ago(ctx.services.redis, f"{_IMAGE_REF}@{digest}" if digest else _IMAGE_REF)


async def _seen_long_ago(redis, target):
    first_seen = time.time() - settings.CACHED_TEMPLATE_UPDATE_GRACE_SECONDS - 60
    image_ref = target.split("@", 1)[0]
    await redis.redis.set(f"cached_template_target_since:{image_ref}", f"{first_seen!r} {target}")


# --- a new recommended image reaches nodes on their own pre-pull -------------------------
#
# 2 Dec: the default image was pushed again under the same tag; every idle node still holding the
# old content was zeroed from the next check, before its executor had been told of the new digest.
# A new or re-pushed recommended image is judged only once the executor was told it and finished one
# pull attempt, or once this validator has judged against it for the grace; a new tag and the same
# tag re-pushed give the same verdict.

_NEW_REF = "daturaai/torch:2.4.1"
_NEW_IMAGE = DefaultDockerImage(
    docker_image="daturaai/torch", docker_image_tag="2.4.1", docker_image_size=12_000_000_000
)
# An established node: first sweep long done, its record is of the image it was last told.
_ESTABLISHED = {"first_sweep_ok_at": "2026-09-20T10:00:00Z", "last_outcome": "sweep_ok", "pull_error": None}


def _republish_ctx(context_factory, redis, prefetch_doc):
    """Same tag, new content: the node holds the old digest (bbb), the registry now serves aaa."""
    return context_factory(
        services=build_services(backend=_backend(images=[_IMAGE]), redis=redis),
        config=_config_with_digests({_IMAGE_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh_seq(_result(stdout=_LOCAL_MISMATCH), _result(stdout=prefetch_doc)),
    )


def _new_tag_ctx(context_factory, redis, prefetch_doc):
    """New tag: the node holds the previous recommended image only, so the new one is not cached."""
    return context_factory(
        services=build_services(backend=_backend(images=[_NEW_IMAGE]), redis=redis),
        config=_config_with_digests({_NEW_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh_seq(_result(exit_status=1), _result(exit_status=1), _result(stdout=prefetch_doc)),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("make_ctx", [_republish_ctx, _new_tag_ctx], ids=["same-tag", "new-tag"])
async def test_a_new_recommended_image_does_not_zero_an_idle_node_before_its_pre_pull(
    context_factory, monkeypatch, make_ctx
):
    # The executor's last refresh was told the previous image (digest bbb under the old ref).
    doc = _prefetch_doc(**_ESTABLISHED, expected_digest="sha256:bbb")
    ctx = make_ctx(context_factory, _fake_redis_service(), doc)

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.UPDATE_PENDING.reason
    assert result.event.severity == "info"
    grace = result.event.what_we_saw["update_grace"]
    assert grace["pending"] is True
    assert grace["executor_attempted"] is False
    assert grace["target"].endswith(f"@{_IMAGE_DIGEST}")


@pytest.mark.asyncio
@pytest.mark.parametrize("make_ctx", [_republish_ctx, _new_tag_ctx], ids=["same-tag", "new-tag"])
async def test_a_failed_pull_of_the_new_image_does_not_zero_the_node_inside_the_window(
    context_factory, monkeypatch, make_ctx
):
    # DAH-7596: the window is the time to see a bad switch and roll it back before providers lose score.
    ref = _IMAGE_REF if make_ctx is _republish_ctx else _NEW_REF
    doc = _prefetch_doc(first_sweep_ok_at="2026-09-20T10:00:00Z", image_ref=ref)
    ctx = make_ctx(context_factory, _fake_redis_service(), doc)

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.UPDATE_PENDING.reason
    assert result.event.what_we_saw["update_grace"]["executor_attempted"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("make_ctx", [_republish_ctx, _new_tag_ctx], ids=["same-tag", "new-tag"])
async def test_a_failed_pull_of_the_new_image_zeroes_the_node_after_the_window(
    context_factory, monkeypatch, make_ctx
):
    ref = _IMAGE_REF if make_ctx is _republish_ctx else _NEW_REF
    doc = _prefetch_doc(first_sweep_ok_at="2026-09-20T10:00:00Z", image_ref=ref)
    redis = _fake_redis_service()
    ctx = make_ctx(context_factory, redis, doc)
    await _seen_long_ago(redis, f"{ref}@{_IMAGE_DIGEST}")
    old = time.time() - settings.CACHED_TEMPLATE_FRESH_NODE_GRACE_SECONDS - 60
    await redis.redis.set(f"cached_template_first_uncached:{ctx.executor.uuid}", repr(old))

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is False
    assert _PULL_ERROR in result.event.remediation


@pytest.mark.asyncio
async def test_the_update_window_is_longer_than_the_fresh_node_grace(context_factory, monkeypatch):
    # Past the 30 min fresh-node grace, still inside the image-switch window.
    redis = _fake_redis_service()
    ctx = _new_tag_ctx(context_factory, redis, _prefetch_doc(**_ESTABLISHED, expected_digest="sha256:bbb"))
    first_seen = time.time() - settings.CACHED_TEMPLATE_FRESH_NODE_GRACE_SECONDS - 60
    await redis.redis.set(
        f"cached_template_target_since:{_NEW_REF}", f"{first_seen!r} {_NEW_REF}@{_IMAGE_DIGEST}"
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert settings.CACHED_TEMPLATE_UPDATE_GRACE_SECONDS == 3 * 3600
    assert result.passed is True
    assert result.event.what_we_saw["update_grace"]["grace_seconds"] == 3 * 3600


@pytest.mark.asyncio
@pytest.mark.parametrize("make_ctx", [_republish_ctx, _new_tag_ctx], ids=["same-tag", "new-tag"])
@pytest.mark.parametrize("doc", [_prefetch_doc(**_ESTABLISHED, expected_digest="sha256:bbb"), ""])
async def test_the_executor_cannot_hold_the_window_open_past_the_grace(
    context_factory, monkeypatch, make_ctx, doc
):
    # Not told, or no document at all: the window is the validator's own, from its first judgement.
    redis = _fake_redis_service()
    ctx = make_ctx(context_factory, redis, doc)
    ref = _IMAGE_REF if make_ctx is _republish_ctx else _NEW_REF
    await _seen_long_ago(redis, f"{ref}@{_IMAGE_DIGEST}")
    # Not a newly found node either, so the fresh-node grace is closed too.
    old = time.time() - settings.CACHED_TEMPLATE_FRESH_NODE_GRACE_SECONDS - 60
    await redis.redis.set(f"cached_template_first_uncached:{ctx.executor.uuid}", repr(old))

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.what_we_saw["update_grace"]["pending"] is False


def _rolled_back_doc(last_outcome_at):
    """The default moved back to a tag (_NEW_REF, e.g. -lium5 -> -lium1) the executor pulled before."""
    doc = json.loads(_prefetch_doc(**_ESTABLISHED, image_ref=_NEW_REF))
    doc["images"][_NEW_REF]["last_outcome_at"] = last_outcome_at
    return json.dumps(doc)


@pytest.mark.asyncio
async def test_a_rollback_to_an_image_the_executor_handled_before_still_gets_the_update_window(
    context_factory, monkeypatch
):
    # Its record of the rolled-back tag, same digest, is from before the tag became current again.
    ctx = _new_tag_ctx(context_factory, _fake_redis_service(), _rolled_back_doc("2026-09-20T10:00:00Z"))

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.UPDATE_PENDING.reason
    assert result.event.what_we_saw["update_grace"]["executor_attempted"] is False


@pytest.mark.asyncio
async def test_an_attempt_inside_the_window_does_not_close_it(context_factory, monkeypatch):
    # A failed pull of the current target after the window opened: the node stays pending until the window ends.
    doc = json.loads(_prefetch_doc(first_sweep_ok_at="2026-09-20T10:00:00Z", image_ref=_NEW_REF))
    doc["images"][_NEW_REF]["last_outcome_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 60))
    ctx = _new_tag_ctx(context_factory, _fake_redis_service(), json.dumps(doc))

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.UPDATE_PENDING.reason
    assert result.event.what_we_saw["update_grace"]["executor_attempted"] is True


@pytest.mark.asyncio
async def test_a_held_pull_lock_is_not_the_executors_attempt(context_factory, monkeypatch):
    doc = json.loads(_prefetch_doc(**_ESTABLISHED))
    doc["images"][_IMAGE_REF]["last_outcome"] = "lock_held"
    ctx = _republish_ctx(context_factory, _fake_redis_service(), json.dumps(doc))

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.event.reason_code == Msg.UPDATE_PENDING.reason


def _cycle_ctx(context_factory, redis, snapshot_digest):
    """A node holding bbb, judged in a cycle whose start-of-cycle snapshot says `snapshot_digest`."""
    return context_factory(
        services=build_services(backend=_backend(images=[_IMAGE]), redis=redis),
        config=_config_with_digests({_IMAGE_REF: snapshot_digest}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh_seq(_result(stdout=_LOCAL_MISMATCH), _result(stdout=_prefetch_doc(**_ESTABLISHED))),
    )


@pytest.mark.asyncio
async def test_a_node_that_pulled_a_push_newer_than_the_cycle_snapshot_passes_both_cycles(
    context_factory, live_digest
):
    # The tag moved to bbb after this cycle's snapshot (aaa) was read, and the node already pulled bbb.
    # The next cycle's snapshot says bbb. Both cycles judge the same installed image the same way.
    redis = _fake_redis_service()
    await _seen_long_ago(redis, f"{_IMAGE_REF}@{_IMAGE_DIGEST}")
    live_digest["digest"] = "sha256:bbb"

    first = await CachedTemplateVerificationCheck().run(_cycle_ctx(context_factory, redis, _IMAGE_DIGEST))
    second = await CachedTemplateVerificationCheck().run(_cycle_ctx(context_factory, redis, "sha256:bbb"))

    assert first.passed is second.passed is True
    assert first.event.reason_code == second.event.reason_code == Msg.DIGEST_MATCH.reason
    assert first.event.what_we_saw["snapshot_digest"] == _IMAGE_DIGEST
    assert first.event.what_we_saw["backend_digest"] == "sha256:bbb"


@pytest.mark.asyncio
async def test_a_stale_node_is_still_judged_when_the_registry_confirms_the_snapshot(context_factory, live_digest):
    redis = _fake_redis_service()
    await _seen_long_ago(redis, f"{_IMAGE_REF}@{_IMAGE_DIGEST}")
    live_digest["digest"] = _IMAGE_DIGEST

    result = await CachedTemplateVerificationCheck().run(_cycle_ctx(context_factory, redis, _IMAGE_DIGEST))

    assert result.passed is False
    assert result.event.reason_code == Msg.DIGEST_MISMATCH.reason
    assert "snapshot_digest" not in result.event.what_we_saw


@pytest.mark.asyncio
async def test_adjacent_cycles_agree_on_a_loaded_image_when_the_registry_cannot_confirm_the_snapshot(
    context_factory, live_digest
):
    # The node loaded bbb (its executor was told bbb and its pull finished). This cycle's snapshot still
    # says aaa, a digest judged long ago, and the registry gives no answer: the mismatch is unconfirmed.
    # The next cycle's snapshot says bbb. No download happens between the cycles.
    redis = _fake_redis_service()
    await _seen_long_ago(redis, f"{_IMAGE_REF}@{_IMAGE_DIGEST}")
    live_digest["digest"] = None
    doc = _prefetch_doc(**_ESTABLISHED, expected_digest="sha256:bbb")

    def cycle(snapshot):
        return context_factory(
            services=build_services(backend=_backend(images=[_IMAGE]), redis=redis),
            config=_config_with_digests({_IMAGE_REF: snapshot}),
            state=build_state(gpu_model=_GPU, specs=_SPECS),
            ssh=_ssh_seq(_result(stdout=_LOCAL_MISMATCH), _result(stdout=doc)),
        )

    first = await CachedTemplateVerificationCheck().run(cycle(_IMAGE_DIGEST))
    second = await CachedTemplateVerificationCheck().run(cycle("sha256:bbb"))

    assert first.passed is second.passed is True
    assert first.event.reason_code == Msg.DIGEST_SKIPPED.reason
    assert first.event.what_we_saw["digest_unconfirmed"] == _IMAGE_DIGEST
    assert first.updates["state"].recommended_image_digest_match is None
    assert second.event.reason_code == Msg.DIGEST_MATCH.reason


_MISSING = (_result(exit_status=1), _result(exit_status=1))  # both inspects of a not-cached image
_LOCAL_OLD = '["daturaai/torch@sha256:ccc"]'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first_reads", [_MISSING, (_result(stdout=_LOCAL_OLD),)], ids=["missing", "older-image"]
)
async def test_a_pull_of_a_newer_push_completed_mid_check_is_judged_against_the_tag_resolved_again(
    context_factory, live_digest, first_reads
):
    # The snapshot and the first registry answer say aaa; the tag then moves to bbb and the executor
    # finishes pulling bbb before its record is read. The tag is resolved again, the image inspected
    # again, and the node judged on bbb.
    redis = _fake_redis_service()
    await _seen_long_ago(redis, f"{_IMAGE_REF}@{_IMAGE_DIGEST}")
    live_digest["digest"] = [_IMAGE_DIGEST, "sha256:bbb"] if len(first_reads) == 1 else ["sha256:bbb"]
    doc = _prefetch_doc(**_ESTABLISHED, expected_digest="sha256:bbb")
    ctx = context_factory(
        services=build_services(backend=_backend(images=[_IMAGE]), redis=redis),
        config=_config_with_digests({_IMAGE_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh_seq(*first_reads, _result(stdout=doc), _result(stdout=_LOCAL_MISMATCH)),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.DIGEST_MATCH.reason
    saw = result.event.what_we_saw
    assert (saw["backend_digest"], saw["snapshot_digest"], saw["local_digest"]) == (
        "sha256:bbb", _IMAGE_DIGEST, "sha256:bbb"
    )


@pytest.mark.asyncio
async def test_a_failed_attempt_at_the_snapshot_digest_keeps_the_snapshot_verdict_without_a_registry_answer(
    context_factory, live_digest
):
    redis = _fake_redis_service()
    await _seen_long_ago(redis, f"{_IMAGE_REF}@{_IMAGE_DIGEST}")
    live_digest["digest"] = None
    doc = _prefetch_doc(first_sweep_ok_at="2026-09-20T10:00:00Z")  # pull_failed at sha256:aaa
    ctx = context_factory(
        services=build_services(backend=_backend(images=[_IMAGE]), redis=redis),
        config=_config_with_digests({_IMAGE_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh_seq(_result(stdout=_LOCAL_MISMATCH), _result(stdout=doc)),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.DIGEST_MISMATCH.reason
    assert "digest_unconfirmed" not in result.event.what_we_saw
    assert _PULL_ERROR in result.event.remediation


@pytest.mark.asyncio
@pytest.mark.parametrize("first_reads", [_MISSING, (_result(stdout=_LOCAL_MISMATCH),)], ids=["missing", "mismatch"])
async def test_a_pull_that_completes_between_the_inspect_and_the_prefetch_read_is_judged_on_the_fresh_image(
    context_factory, first_reads
):
    # The inspect sees the old (or no) image, the executor then finishes its pull of the digest this
    # validator expects, and its record says so: the verdict comes from the image the node holds now.
    redis = _fake_redis_service()
    await _seen_long_ago(redis, f"{_IMAGE_REF}@{_IMAGE_DIGEST}")
    doc = _prefetch_doc(**_ESTABLISHED)  # up_to_date at sha256:aaa
    ctx = context_factory(
        services=build_services(backend=_backend(images=[_IMAGE]), redis=redis),
        config=_config_with_digests({_IMAGE_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh_seq(*first_reads, _result(stdout=doc), _result(stdout=_LOCAL_MATCH)),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.DIGEST_MATCH.reason
    saw = result.event.what_we_saw
    assert (saw["cached"], saw["digest_match"], saw["local_digest"]) == (True, True, _IMAGE_DIGEST)
    assert saw["inspect_before_pull"]["cached"] is (len(first_reads) == 1)
    assert result.updates["state"].recommended_image_digest_match is True


@pytest.mark.asyncio
async def test_the_fresh_inspect_matches_when_the_expected_digest_is_not_the_first_repo_digest(context_factory):
    redis = _fake_redis_service()
    await _seen_long_ago(redis, f"{_IMAGE_REF}@{_IMAGE_DIGEST}")
    doc = _prefetch_doc(**_ESTABLISHED)  # up_to_date at sha256:aaa
    ctx = context_factory(
        services=build_services(backend=_backend(images=[_IMAGE]), redis=redis),
        config=_config_with_digests({_IMAGE_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh_seq(_result(stdout=_LOCAL_MISMATCH), _result(stdout=doc), _result(stdout=_LOCAL_EXPECTED_SECOND)),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.DIGEST_MATCH.reason
    assert result.event.what_we_saw["local_digest"] == _IMAGE_DIGEST


@pytest.mark.asyncio
async def test_a_completed_pull_does_not_pass_a_node_still_holding_the_old_image(context_factory):
    redis = _fake_redis_service()
    await _seen_long_ago(redis, f"{_IMAGE_REF}@{_IMAGE_DIGEST}")
    ctx = context_factory(
        services=build_services(backend=_backend(images=[_IMAGE]), redis=redis),
        config=_config_with_digests({_IMAGE_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh_seq(
            _result(stdout=_LOCAL_MISMATCH),
            _result(stdout=_prefetch_doc(**_ESTABLISHED)),
            _result(stdout=_LOCAL_MISMATCH),
        ),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.DIGEST_MISMATCH.reason


@pytest.mark.asyncio
async def test_update_window_is_kept_from_the_first_judgement(context_factory, monkeypatch):
    redis = _fake_redis_service()

    ref = "daturaai/torch:2.4.0"

    first = await redis.target_current_since(ref, f"{ref}@sha256:aaa", 1_000.0, 3600)
    again = await redis.target_current_since(ref, f"{ref}@sha256:aaa", 2_000.0, 3600)
    other = await redis.target_current_since(ref, f"{ref}@sha256:ccc", 3_000.0, 3600)

    assert first == again == 1_000.0
    assert other == 3_000.0


@pytest.mark.asyncio
async def test_a_target_restored_after_another_push_opens_a_new_window(context_factory):
    # Review: aaa, then ccc, then aaa again under the same tag. Nodes that pulled ccc in between get the
    # pre-pull window for the restored aaa, counted from its return rather than its first sighting.
    redis = _fake_redis_service()
    ref = "daturaai/torch:2.4.0"

    await redis.target_current_since(ref, f"{ref}@sha256:aaa", 1_000.0, 3600)
    await redis.target_current_since(ref, f"{ref}@sha256:ccc", 2_000.0, 3600)
    restored = await redis.target_current_since(ref, f"{ref}@sha256:aaa", 3_000.0, 3600)

    assert restored == 3_000.0


@pytest.mark.asyncio
async def test_a_default_tag_moved_away_and_back_opens_a_new_window(context_factory):
    # Review: lium1 -> lium5 -> lium1. The lium1 key is not judged while lium5 is the default, so only the
    # cycle's default list can tell it left; on its return it is current from then, not from its first sighting.
    redis = _fake_redis_service()
    lium1, lium5, other = "daturaai/pytorch:lium1", "daturaai/pytorch:lium5", "daturaai/pytorch:cuda13"

    await redis.note_default_image_refs([lium1, other])
    await redis.target_current_since(lium1, f"{lium1}@sha256:aaa", 1_000.0, 3600)
    await redis.target_current_since(other, f"{other}@sha256:bbb", 1_000.0, 3600)
    await redis.note_default_image_refs([lium5, other])
    await redis.note_default_image_refs([lium1, other])

    assert await redis.target_current_since(lium1, f"{lium1}@sha256:aaa", 3_000.0, 3600) == 3_000.0


@pytest.mark.asyncio
async def test_a_change_of_the_default_list_opens_a_new_window_for_every_default(context_factory):
    # A tag leaves the list: nodes that recommended it now get another default, which is a switch for them too.
    redis = _fake_redis_service()
    removed, fallback = "daturaai/pytorch:cuda13", "daturaai/pytorch:cuda12"

    await redis.note_default_image_refs([removed, fallback])
    await redis.target_current_since(fallback, f"{fallback}@sha256:bbb", 1_000.0, 3600)
    await redis.note_default_image_refs([fallback])

    assert await redis.target_current_since(fallback, f"{fallback}@sha256:bbb", 3_000.0, 3600) == 3_000.0


@pytest.mark.asyncio
async def test_a_default_that_left_before_the_list_was_first_recorded_opens_a_new_window_on_its_return(context_factory):
    # lium1's window key is from before this validator kept the list; lium5 was already the default at the first record
    redis = _fake_redis_service()
    lium1, lium5 = "daturaai/pytorch:lium1", "daturaai/pytorch:lium5"

    await redis.target_current_since(lium1, f"{lium1}@sha256:aaa", 1_000.0, 3600)
    await redis.note_default_image_refs([lium5])
    await redis.target_current_since(lium5, f"{lium5}@sha256:bbb", 2_000.0, 3600)
    await redis.note_default_image_refs([lium5])
    await redis.note_default_image_refs([lium1])

    assert await redis.target_current_since(lium1, f"{lium1}@sha256:aaa", 3_000.0, 3600) == 3_000.0


@pytest.mark.asyncio
async def test_the_first_record_of_the_list_forgets_no_window(context_factory):
    redis = _fake_redis_service()
    ref = "daturaai/pytorch:lium1"
    await redis.target_current_since(ref, f"{ref}@sha256:aaa", 1_000.0, 3600)
    await redis.note_default_image_refs([ref])

    assert await redis.target_current_since(ref, f"{ref}@sha256:aaa", 3_000.0, 3600) == 1_000.0


@pytest.mark.asyncio
async def test_an_empty_default_list_forgets_no_window(context_factory):
    redis = _fake_redis_service()
    ref = "daturaai/pytorch:lium1"
    await redis.note_default_image_refs([ref])
    await redis.target_current_since(ref, f"{ref}@sha256:aaa", 1_000.0, 3600)
    await redis.note_default_image_refs([])

    assert await redis.target_current_since(ref, f"{ref}@sha256:aaa", 3_000.0, 3600) == 1_000.0


@pytest.mark.asyncio
async def test_an_update_pending_verdict_tells_the_rental_probe_to_skip(context_factory):
    # Review: UPDATE_PENDING passes a node that still holds the previous image; the rental probe needs the current one.
    doc = _prefetch_doc(**_ESTABLISHED, expected_digest="sha256:bbb")
    pending = await CachedTemplateVerificationCheck().run(_republish_ctx(context_factory, _fake_redis_service(), doc))
    redis = _fake_redis_service()
    await _seen_long_ago(redis, f"{_IMAGE_REF}@{_IMAGE_DIGEST}")
    judged = await CachedTemplateVerificationCheck().run(_cycle_ctx(context_factory, redis, _IMAGE_DIGEST))

    assert pending.event.reason_code == Msg.UPDATE_PENDING.reason
    assert pending.updates["state"].recommended_image_update_pending is True
    assert judged.event.reason_code == Msg.DIGEST_MISMATCH.reason
    assert judged.updates["state"].recommended_image_update_pending is False


@pytest.mark.asyncio
async def test_digest_mismatch_with_no_named_cause_keeps_its_own_remediation_from_prefetch_state(
    context_factory, monkeypatch
):
    doc = _prefetch_doc(
        first_sweep_ok_at="2026-09-20T10:00:00Z", pull_error=None, last_outcome="sweep_ok"
    )
    ctx = _mismatch_ctx(context_factory, monkeypatch, _result(stdout=doc))

    await _no_image_switch_in_progress(ctx)
    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.DIGEST_MISMATCH.reason
    assert result.event.remediation == Msg.DIGEST_MISMATCH.remediation


@pytest.mark.asyncio
async def test_digest_mismatch_without_a_prefetch_document_calls_the_image_stale(
    context_factory, monkeypatch
):
    ctx = _mismatch_ctx(context_factory, monkeypatch, _result(exit_status=1))
    await _seen_long_ago(ctx.services.redis, f"{_IMAGE_REF}@{_IMAGE_DIGEST}")

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.event.reason_code == Msg.DIGEST_MISMATCH.reason
    assert "to see why the image on the host is stale." in result.event.remediation
    assert "why the image is missing" not in result.event.remediation


def test_cached_template_messages_carry_no_placeholder():
    for template in (Msg.NOT_CACHED, Msg.PENDING, Msg.DIGEST_MISMATCH):
        assert "<" not in (template.remediation or ""), template.reason


@pytest.mark.asyncio
async def test_digest_mismatch_gets_no_fresh_node_grace(context_factory, monkeypatch):
    redis = _fake_redis_service()
    ctx = context_factory(
        services=build_services(backend=_backend(images=[_IMAGE]), redis=redis),
        config=_config_with_digests({_IMAGE_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh_seq(_result(stdout=_LOCAL_MISMATCH), _result(stdout=_prefetch_doc())),
    )

    await _no_image_switch_in_progress(ctx)
    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.DIGEST_MISMATCH.reason
    assert "fresh_node_grace" not in result.event.what_we_saw


@pytest.mark.asyncio
async def test_remediation_quotes_the_executors_pull_error(context_factory, monkeypatch):
    redis = _fake_redis_service()
    doc = _prefetch_doc(first_sweep_ok_at="2026-09-20T10:00:00Z")
    ctx = _uncached_ctx(
        context_factory, monkeypatch, redis, doc, digests={_IMAGE_REF: _IMAGE_DIGEST}
    )

    await _no_image_switch_in_progress(ctx)
    result = await CachedTemplateVerificationCheck().run(ctx)

    remediation = result.event.remediation
    assert _PULL_ERROR in remediation
    assert "registry-1.docker.io and production.cloudflare.docker.com" in remediation
    assert "cache_template_service" not in remediation


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            '404 Client Error: Not Found ("No such image: daturaai/torch@sha256:aaa")',
            "update the executor",
        ),
        ("toomanyrequests: You have reached your pull rate limit", "docker login"),
        ("write /var/lib/docker/tmp/x: no space left on device", "free disk"),
        ("manifest for daturaai/torch@sha256:aaa not found: manifest unknown", "registry mirror"),
        ("unauthorized: authentication required", "Docker login"),
        # A status code inside a digest is not the registry's answer.
        (
            "Get https://registry-1.docker.io/v2/daturaai/torch/manifests/sha256:ab403f: "
            "net/http: TLS handshake timeout",
            "outbound connection",
        ),
        ("pull daturaai/torch@sha256:c404e failed: connection reset by peer", "outbound connection"),
        ("something new", "docker pull daturaai/torch@sha256:aaa"),
    ],
)
def test_remediation_names_the_next_step_for_the_error(error, expected):
    state = json.loads(_prefetch_doc(pull_error=error))

    text = _remediation_from_prefetch_state(state, _IMAGE_REF, "daturaai/torch@sha256:aaa", cached=False)

    assert error[:40] in text
    assert expected in text


@pytest.mark.parametrize("images", [["x"], {_IMAGE_REF: "x"}])
def test_a_malformed_images_map_names_no_cause(images):
    state = {"last_outcome": "sweep_ok", "images": images}

    assert _remediation_from_prefetch_state(state, _IMAGE_REF, _IMAGE_REF, cached=False) is None


def test_a_later_disk_shortage_wins_over_an_older_pull_error():
    state = {"last_outcome": "sweep_ok", "images": {_IMAGE_REF: {
        "last_outcome": "insufficient_disk", "last_pull_error": _PULL_ERROR,
        "last_disk_required_bytes": 40 * 1024**3, "last_disk_available_bytes": 10 * 1024**3,
    }}}

    text = _remediation_from_prefetch_state(state, _IMAGE_REF, _IMAGE_REF, cached=False)

    assert "lack of disk" in text
    assert _PULL_ERROR not in text


def test_remediation_does_not_quote_an_error_a_later_sweep_moved_past():
    state = {"last_outcome": "sweep_ok", "images": {_IMAGE_REF: {
        "last_outcome": "up_to_date", "last_pull_error": _PULL_ERROR,
    }}}

    assert _remediation_from_prefetch_state(state, _IMAGE_REF, _IMAGE_REF, cached=False) is None


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ({"unavailable": "missing"}, "published no pre-pull state (missing)"),
        (
            {"last_outcome": "prefetch_disabled_no_backend_url", "images": {}},
            "COMPUTE_REST_API_URL",
        ),
        (
            {"last_outcome": "sweep_ok", "images": {_IMAGE_REF: {
                "last_outcome": "insufficient_disk",
                "last_disk_required_bytes": 90 * 1024**3,
                "last_disk_available_bytes": 20 * 1024**3,
            }}},
            "needs 90 GiB free and has 20 GiB",
        ),
        (
            {"last_outcome": "sweep_ok", "images": {_IMAGE_REF: {
                "last_outcome": "pull_ok", "last_pull_ok_at": "2026-09-20T10:00:00Z",
            }}},
            "no longer on the host",
        ),
    ],
)
def test_remediation_reads_the_loop_and_disk_outcomes(state, expected):
    assert expected in _remediation_from_prefetch_state(state, _IMAGE_REF, _IMAGE_REF, cached=False)


def test_remediation_without_a_prefetch_document_says_why_the_image_fails():
    missing = _remediation_from_prefetch_state({"unavailable": "empty"}, _IMAGE_REF, _IMAGE_REF, cached=False)
    stale = _remediation_from_prefetch_state({"unavailable": "empty"}, _IMAGE_REF, _IMAGE_REF, cached=True)

    assert missing.endswith("to see why the image is missing.")
    assert stale.endswith("to see why the image on the host is stale.")


# --- DAH-7596: the switch window opens only when the recommended image changes ---


@pytest.mark.asyncio
async def test_a_missing_registry_digest_does_not_reopen_the_switch_window(context_factory, monkeypatch):
    redis = _fake_redis_service()
    long_ago = time.time() - settings.CACHED_TEMPLATE_UPDATE_GRACE_SECONDS - 60
    await redis.target_current_since(_IMAGE_REF, f"{_IMAGE_REF}@{_IMAGE_DIGEST}", long_ago, 3600)

    without_digest = await redis.target_current_since(_IMAGE_REF, _IMAGE_REF, time.time(), 3600)
    digest_back = await redis.target_current_since(_IMAGE_REF, f"{_IMAGE_REF}@{_IMAGE_DIGEST}", time.time(), 3600)

    assert without_digest == digest_back == long_ago


@pytest.mark.asyncio
async def test_a_digest_that_arrives_late_does_not_reopen_the_switch_window(context_factory, monkeypatch):
    redis = _fake_redis_service()
    long_ago = time.time() - settings.CACHED_TEMPLATE_UPDATE_GRACE_SECONDS - 60
    await redis.target_current_since(_IMAGE_REF, _IMAGE_REF, long_ago, 3600)

    since = await redis.target_current_since(_IMAGE_REF, f"{_IMAGE_REF}@{_IMAGE_DIGEST}", time.time(), 3600)

    assert since == long_ago



def _passing_ctx_with_snapshot(context_factory, redis, snapshot_digest):
    """A node holding the image its cycle's snapshot names, judged with that snapshot."""
    return context_factory(
        services=build_services(backend=_backend(images=[_IMAGE]), redis=redis),
        config=_config_with_digests({_IMAGE_REF: snapshot_digest}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh(stdout=f'["daturaai/torch@{snapshot_digest}"]'),
    )


@pytest.mark.asyncio
async def test_an_older_observation_completing_late_does_not_overwrite_the_newer_target(
    context_factory, monkeypatch, live_digest
):
    # Out-of-order completion: a check with the old snapshot (aaa) finishes after the registry moved to bbb.
    redis = _fake_redis_service()
    newer = f"{_IMAGE_REF}@sha256:bbb"
    await redis.target_current_since(_IMAGE_REF, newer, 200.0, 3600)
    live_digest["digest"] = "sha256:bbb"

    await CachedTemplateVerificationCheck().run(_passing_ctx_with_snapshot(context_factory, redis, "sha256:aaa"))

    held = await redis.held_target_since(_IMAGE_REF)
    assert (held.since, held.target) == (200.0, newer)


@pytest.mark.asyncio
async def test_no_registry_answer_keeps_the_held_target(context_factory, monkeypatch, live_digest):
    redis = _fake_redis_service()
    newer = f"{_IMAGE_REF}@sha256:bbb"
    await redis.target_current_since(_IMAGE_REF, newer, 200.0, 3600)
    live_digest["digest"] = None

    await CachedTemplateVerificationCheck().run(_passing_ctx_with_snapshot(context_factory, redis, "sha256:aaa"))

    held = await redis.held_target_since(_IMAGE_REF)
    assert (held.since, held.target) == (200.0, newer)


@pytest.mark.asyncio
async def test_cycle_setup_keeps_the_window_start_while_the_image_stays(context_factory, monkeypatch):
    redis = _fake_redis_service()
    target = f"{_IMAGE_REF}@{_IMAGE_DIGEST}"

    first = await redis.target_current_since(_IMAGE_REF, target, 100.0, 3600)
    next_cycle = await redis.target_current_since(_IMAGE_REF, target, 1_000.0, 3600)

    assert first == next_cycle == 100.0


@pytest.mark.asyncio
async def test_repeated_checks_of_the_same_image_do_not_repeat_the_write(context_factory, monkeypatch):
    # Cycle setup wrote the window; every check in the cycle only reads it.
    redis = _fake_redis_service()
    await redis.target_current_since(_NEW_REF, f"{_NEW_REF}@{_IMAGE_DIGEST}", time.time(), 3600)
    writes = Mock(wraps=redis.redis.set)
    monkeypatch.setattr(redis.redis, "set", writes)
    monkeypatch.setattr(redis.redis, "pipeline", Mock(side_effect=AssertionError("no write expected")))

    for _ in range(3):
        doc = _prefetch_doc(**_ESTABLISHED, expected_digest="sha256:bbb")
        result = await CachedTemplateVerificationCheck().run(_new_tag_ctx(context_factory, redis, doc))
        assert result.event.reason_code == Msg.UPDATE_PENDING.reason

    target_key = f"cached_template_target_since:{_NEW_REF}"
    assert [c for c in writes.call_args_list if c.args[0] == target_key] == []


@pytest.mark.asyncio
async def test_a_stale_snapshot_check_after_a_mid_cycle_change_is_pending_not_zeroed(context_factory, monkeypatch):
    # The key moved to the registry's newer digest mid-cycle; a check still on the cycle snapshot cannot judge it.
    redis = _fake_redis_service()
    await _seen_long_ago(redis, f"{_NEW_REF}@sha256:ccc")
    doc = _prefetch_doc(**_ESTABLISHED, expected_digest="sha256:bbb")

    result = await CachedTemplateVerificationCheck().run(_new_tag_ctx(context_factory, redis, doc))

    assert result.passed is True
    assert result.event.reason_code == Msg.UPDATE_PENDING.reason


@pytest.mark.asyncio
async def test_cycle_setup_writes_each_default_image_window_once(context_factory, monkeypatch):
    from core.validator import Validator

    redis = _fake_redis_service()
    host = Mock(redis_service=redis, log=Mock())

    await Validator.note_default_image_targets_or_warn(host, {_IMAGE_REF: _IMAGE_DIGEST, _NEW_REF: "sha256:bbb"}, 0.0)

    assert (await redis.held_target_since(_IMAGE_REF)).target == f"{_IMAGE_REF}@{_IMAGE_DIGEST}"
    assert (await redis.held_target_since(_NEW_REF)).target == f"{_NEW_REF}@sha256:bbb"


@pytest.mark.asyncio
async def test_a_passing_node_that_shows_a_mid_cycle_change_starts_its_window(context_factory, monkeypatch, live_digest):
    # Snapshot aaa; the node already holds bbb, which the registry serves now: later misses get the new window.
    redis = _fake_redis_service()
    await redis.target_current_since(_IMAGE_REF, f"{_IMAGE_REF}@{_IMAGE_DIGEST}", 100.0, 3600)
    live_digest["digest"] = "sha256:bbb"
    ctx = context_factory(
        services=build_services(backend=_backend(images=[_IMAGE]), redis=redis),
        config=_config_with_digests({_IMAGE_REF: _IMAGE_DIGEST}),
        state=build_state(gpu_model=_GPU, specs=_SPECS),
        ssh=_ssh(stdout='["daturaai/torch@sha256:bbb"]'),
    )

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    held = await redis.held_target_since(_IMAGE_REF)
    assert held.target == f"{_IMAGE_REF}@sha256:bbb"
    assert held.since > 100.0


@pytest.mark.asyncio
async def test_an_older_registry_read_never_overwrites_a_newer_one(context_factory, monkeypatch):
    # bbb was read from the registry at 150, ccc at 250; the bbb write finishes last and loses.
    redis = _fake_redis_service()
    newer, older = f"{_IMAGE_REF}@sha256:ccc", f"{_IMAGE_REF}@sha256:bbb"
    await redis.target_current_since(_IMAGE_REF, newer, 260.0, 3600, observed_at=250.0)

    late = await redis.target_current_since(_IMAGE_REF, older, 300.0, 3600, observed_at=150.0)

    assert late == 300.0  # the late check is pending, never zeroed
    held = await redis.held_target_since(_IMAGE_REF)
    assert (held.since, held.target) == (260.0, newer)


@pytest.mark.asyncio
async def test_two_changes_in_one_cycle_each_start_a_window(context_factory, monkeypatch):
    redis = _fake_redis_service()
    a, b, c = (f"{_IMAGE_REF}@sha256:{d}" for d in ("aaa", "bbb", "ccc"))
    await redis.target_current_since(_IMAGE_REF, a, 100.0, 3600, observed_at=90.0)

    to_b = await redis.target_current_since(_IMAGE_REF, b, 200.0, 3600, observed_at=190.0)
    to_c = await redis.target_current_since(_IMAGE_REF, c, 300.0, 3600, observed_at=290.0)

    assert (to_b, to_c) == (200.0, 300.0)
    assert (await redis.held_target_since(_IMAGE_REF)).target == c


@pytest.mark.asyncio
async def test_a_newer_write_from_another_validator_process_during_the_write_is_kept(context_factory, monkeypatch):
    # Two RedisService instances share Redis but not a lock: WATCH turns our late write into a re-read.
    server = FakeServer()
    first, second = _fake_redis_service(), _fake_redis_service()
    first.redis, second.redis = FakeRedis(server=server), FakeRedis(server=server)
    mine, theirs = f"{_IMAGE_REF}@sha256:bbb", f"{_IMAGE_REF}@sha256:ccc"
    real_pipeline = first.redis.pipeline

    def pipeline_with_a_concurrent_write(*args, **kwargs):
        pipe = real_pipeline(*args, **kwargs)
        real_execute = pipe.execute

        async def execute(*a, **kw):
            await second.target_current_since(_IMAGE_REF, theirs, 200.0, 3600, observed_at=250.0)
            return await real_execute(*a, **kw)

        pipe.execute = execute
        return pipe

    monkeypatch.setattr(first.redis, "pipeline", pipeline_with_a_concurrent_write)
    since = await first.target_current_since(_IMAGE_REF, mine, 300.0, 3600, observed_at=150.0)

    assert since == 300.0
    assert (await second.held_target_since(_IMAGE_REF)).target == theirs


@pytest.mark.asyncio
async def test_a_key_written_before_this_change_is_read_as_the_oldest(context_factory, monkeypatch):
    redis = _fake_redis_service()
    await redis.redis.set(f"cached_template_target_since:{_IMAGE_REF}", f"100.0 {_IMAGE_REF}@sha256:aaa")

    since = await redis.target_current_since(_IMAGE_REF, f"{_IMAGE_REF}@sha256:bbb", 200.0, 3600, observed_at=150.0)

    assert since == 200.0


@pytest.mark.asyncio
async def test_a_change_rolled_back_mid_cycle_moves_the_window_back(context_factory, monkeypatch, live_digest):
    # Snapshot aaa; another check read bbb; the registry serves aaa again, and this check reads it later.
    redis = _fake_redis_service()
    await redis.target_current_since(_IMAGE_REF, f"{_IMAGE_REF}@sha256:bbb", 100.0, 3600, observed_at=100.0)
    live_digest["digest"] = _IMAGE_DIGEST
    ctx = _republish_ctx(context_factory, redis, _prefetch_doc(**_ESTABLISHED))

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.UPDATE_PENDING.reason
    assert (await redis.held_target_since(_IMAGE_REF)).target == f"{_IMAGE_REF}@{_IMAGE_DIGEST}"


@pytest.mark.asyncio
async def test_a_registry_read_that_agrees_with_the_window_still_outranks_an_older_read(
    context_factory, monkeypatch, live_digest
):
    # Snapshot aaa; this check reads aaa from the registry; a check that read ccc before it finishes later and loses.
    redis = _fake_redis_service()
    held = f"{_IMAGE_REF}@{_IMAGE_DIGEST}"
    await redis.target_current_since(_IMAGE_REF, held, 100.0, 3600, observed_at=90.0)
    read_before_this_check = time.time()

    await CachedTemplateVerificationCheck().run(_republish_ctx(context_factory, redis, _prefetch_doc(**_ESTABLISHED)))
    late = await redis.target_current_since(
        _IMAGE_REF, f"{_IMAGE_REF}@sha256:ccc", time.time(), 3600, observed_at=read_before_this_check
    )

    assert late > 100.0  # the late check is pending, never zeroed
    assert (await redis.held_target_since(_IMAGE_REF))[:2] == (100.0, held)


@pytest.mark.asyncio
async def test_an_unchanged_window_is_not_written_again(context_factory, monkeypatch):
    redis = _fake_redis_service()
    target = f"{_IMAGE_REF}@{_IMAGE_DIGEST}"
    await redis.target_current_since(_IMAGE_REF, target, 100.0, 3600, observed_at=90.0)
    real_pipeline = redis.redis.pipeline
    executed: list[bool] = []

    def counting_pipeline(*args, **kwargs):
        pipe = real_pipeline(*args, **kwargs)
        real_execute = pipe.execute

        async def execute(*a, **kw):
            executed.append(True)
            return await real_execute(*a, **kw)

        pipe.execute = execute
        return pipe

    monkeypatch.setattr(redis.redis, "pipeline", counting_pipeline)
    since = await redis.target_current_since(_IMAGE_REF, target, 200.0, 3600, observed_at=90.0)

    assert since == 100.0
    assert executed == []


@pytest.mark.asyncio
async def test_a_failed_pull_of_a_newer_digest_reads_the_registry_and_gets_the_window(context_factory, live_digest):
    # Snapshot aaa; the tag moved to ccc mid-cycle; the executor was told ccc and its pull failed.
    redis = _fake_redis_service()
    await _seen_long_ago(redis, f"{_IMAGE_REF}@{_IMAGE_DIGEST}")
    live_digest["digest"] = "sha256:ccc"
    doc = _prefetch_doc(first_sweep_ok_at="2026-09-20T10:00:00Z", expected_digest="sha256:ccc")
    ctx = _uncached_ctx(context_factory, None, redis, doc, digests={_IMAGE_REF: _IMAGE_DIGEST})

    result = await CachedTemplateVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.UPDATE_PENDING.reason
    assert result.event.what_we_saw["backend_digest"] == "sha256:ccc"


@pytest.mark.asyncio
async def test_a_failed_write_of_a_newer_read_keeps_the_open_window(context_factory, monkeypatch, live_digest):
    redis = _fake_redis_service()
    await redis.target_current_since(_IMAGE_REF, f"{_IMAGE_REF}@{_IMAGE_DIGEST}", time.time() - 60, 3600, observed_at=90.0)
    monkeypatch.setattr(redis, "target_current_since", AsyncMock(side_effect=ConnectionError("redis write failed")))

    result = await CachedTemplateVerificationCheck().run(_republish_ctx(context_factory, redis, _prefetch_doc(**_ESTABLISHED)))

    assert result.passed is True
    assert result.event.reason_code == Msg.UPDATE_PENDING.reason


@pytest.mark.asyncio
async def test_a_failed_pull_of_a_newer_digest_reads_the_registry_without_a_snapshot_digest(context_factory, live_digest):
    redis = _fake_redis_service()
    await _seen_long_ago(redis, f"{_IMAGE_REF}@{_IMAGE_DIGEST}")
    live_digest["digest"] = "sha256:ccc"
    doc = _prefetch_doc(first_sweep_ok_at="2026-09-20T10:00:00Z", expected_digest="sha256:ccc")

    result = await CachedTemplateVerificationCheck().run(_uncached_ctx(context_factory, None, redis, doc))

    assert result.passed is True
    assert result.event.reason_code == Msg.UPDATE_PENDING.reason
