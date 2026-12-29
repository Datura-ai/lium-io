"""The executor's verified-job record keeps the GPU anchor across every write, except a full set change (DAH-3457).

Through the real RedisService methods on a fakeredis server, in the order the ResultHandler calls them.
"""

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis

from neurons.validators.src.services.task.checks.gpu_attestation_identity import GpuAttestationIdentityCheck
from neurons.validators.src.services.task.checks.gpu_fingerprint import GpuFingerprintCheck
from neurons.validators.src.services.task.checks.spec_change import SpecChangeCheck
from neurons.validators.src.services.task.messages import GpuAttestationIdentityMessages, render_message
from neurons.validators.src.services.task.pipeline import CheckResult, Pipeline
from neurons.validators.src.services.task.pipeline_factory import PipelineFactory
from neurons.validators.src.services.task.result_handler import ResultHandler
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.redis_service import (
    GPUS_TAKEN_OUT_PREFIX,
    VERIFIED_JOB_COUNT_KEY,
    RedisService,
    anchor_uuids,
    gpu_identity_pass_key,
    holder_still_held,
    queue_record_write,
)

from tests.helpers import build_services, build_state, default_executor

EXECUTOR = "11111111-1111-1111-1111-111111111111"


class _Sink:
    async def emit(self, event) -> None:
        return None


def _redis_service() -> RedisService:
    service = RedisService.__new__(RedisService)
    service.redis = FakeRedis(server=FakeServer())
    service.lock = asyncio.Lock()
    return service


async def _record(service: RedisService) -> dict:
    return json.loads(await service.redis.hget(VERIFIED_JOB_COUNT_KEY, f"hk:{EXECUTOR}"))


FAR = 4102444800  # a proof expiry far ahead


async def _proof_ids(service: RedisService, holder: str = f"hk:{EXECUTOR}") -> dict:
    """The holder's proof as UUID -> identity, expiries dropped."""
    return {u: e[0] for u, e in json.loads(await service.redis.get(f"gpu_identity:attested:{holder}")).items()}


class _AttestationFails:
    """GpuAttestationIdentityCheck failing fatally (enforced, or a CC VBIOS below the minimum) with no reset."""

    check_id = GpuAttestationIdentityCheck.check_id
    fatal = True

    async def run(self, ctx):
        event = render_message(GpuAttestationIdentityMessages.MISMATCH, ctx=ctx, check_id=self.check_id, what={})
        return CheckResult(passed=False, event=event, fatal=True)


class _IdentityChecksPass:
    """GpuAttestationIdentityCheck and HardwareIdentityCheck both passing: each clears this cycle's re-anchor."""

    check_id = GpuAttestationIdentityCheck.check_id
    fatal = True

    async def run(self, ctx):
        event = render_message(GpuAttestationIdentityMessages.OK, ctx=ctx, check_id=self.check_id, what={})
        cleared = {"gpu_reanchor_identity_cleared": True, "gpu_reanchor_hardware_cleared": True}
        # its pass hands on the holders it read, as the real check's does
        return CheckResult(
            passed=True, event=event, updates={"gpu_anchor_holders_seen": {}, **(cleared if ctx.gpu_reanchor else {})}
        )


async def _cycle(
    service,
    handler,
    context_factory,
    *,
    uuids: str,
    later_check_fails: bool = False,
    model: str = "A100",
    attestation_fails: bool = False,
    ends_after_fingerprint: bool = False,
    **context,
):
    """One validation cycle as the service runs it: record from Redis, the two GPU-set checks through the real
    Pipeline, the outcome persisted by the ResultHandler. `attestation_fails` adds a fatally failing attestation
    check where the production pipeline runs it relative to the two."""
    verified = await service.get_verified_job_info("hk", EXECUTOR)
    ctx = context_factory(
        state=build_state(gpu_uuids=uuids, gpu_model_count=f"{model}:{len(uuids.split(','))}"),
        verified=verified,
        **context,
    )
    checks = [GpuFingerprintCheck(), SpecChangeCheck(), _IdentityChecksPass()]
    if attestation_fails:
        order = [type(c) for c in PipelineFactory.build_checks()]
        checks.insert(
            1 if order.index(GpuAttestationIdentityCheck) < order.index(SpecChangeCheck) else 2, _AttestationFails()
        )
    if ends_after_fingerprint:
        # the run ends before the spec change decision, whatever ends it
        checks = [GpuFingerprintCheck(), _AttestationFails()]
    ok, events, ctx = await Pipeline(checks, _Sink()).run(ctx)
    await handler._persist_verification_data(
        miner_hotkey="hk", executor_id=EXECUTOR, verified_job_info=verified, context=ctx,
        success=ok and not later_check_fails,
    )
    return ok, ctx, await _record(service)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("swapped", "passes", "anchored_after"),
    [
        ("gpu-003,gpu-004", True, "gpu-003,gpu-004"),  # every card other (a VM host after a reboot): re-anchored
        ("gpu-001,gpu-003", True, "gpu-001,gpu-003"),  # one card other, same count: re-anchored
        ("gpu-003", False, "gpu-001,gpu-002"),  # fewer cards: a dropout, the anchor stays
    ],
)
async def test_a_full_set_of_other_cards_is_re_anchored_and_verified_the_same_cycle(
    context_factory, swapped, passes, anchored_after
):
    """Regression: a node that came back with the same number of other GPUs failed (reset, broken anchor or a hold)
    instead of being verified on its new cards at once."""
    service = _redis_service()
    service.publish = AsyncMock()
    handler = ResultHandler(redis_service=service, dry_run=False)
    await _cycle(service, handler, context_factory, uuids="gpu-001,gpu-002")

    ok, _, record = await _cycle(service, handler, context_factory, uuids=swapped)
    assert ok is passes and record["uuids"] == anchored_after and "anchor_broken" not in record
    # no verification reset for a full set change
    assert service.publish.await_count == (0 if passes else 1)
    if passes:
        assert record["count"] == 2  # verified on the new cards, not reset

    ok, _, record = await _cycle(service, handler, context_factory, uuids=swapped)
    assert record["uuids"] == anchored_after and ok is passes


@pytest.mark.asyncio
async def test_a_successful_cycle_without_an_identity_pass_sets_no_first_anchor_and_renews_no_hold(context_factory):
    """A rented cycle whose identity check refused the set (not fatal while a rental is live) still ends as a success:
    its write needs that check's pass for a first anchor and for the hold."""
    service = _redis_service()
    handler = ResultHandler(redis_service=service, dry_run=False)
    mark = gpu_identity_pass_key(f"hk:{EXECUTOR}")

    def refused_cycle():
        return context_factory(state=build_state(gpu_uuids="gpu-001", gpu_model_count="A100:1"), verified={})

    await handler._persist_verification_data(
        miner_hotkey="hk", executor_id=EXECUTOR, verified_job_info={}, context=refused_cycle(), success=True
    )
    assert (await _record(service))["uuids"] == "" and await service.redis.get(mark) is None

    await service.set_verified_job_info("hk", EXECUTOR, uuids="gpu-001", holders_seen={})
    assert (await _record(service))["uuids"] == "gpu-001"
    await service.redis.delete(mark)
    await handler._persist_verification_data(
        miner_hotkey="hk", executor_id=EXECUTOR, verified_job_info=await _record(service), context=refused_cycle(),
        success=True,
    )
    assert (await _record(service))["uuids"] == "gpu-001" and await service.redis.get(mark) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("refused", ["gpu_attestation_identity_passed", "hardware_identity_passed"])
async def test_a_successful_cycle_with_a_refused_identity_verdict_sets_no_first_anchor(context_factory, refused):
    """A rented cycle that handed on its holders but whose identity verdict was negative (not fatal while a rental is
    live) still ends as a success: its write sets no first anchor and renews no hold."""
    service = _redis_service()
    handler = ResultHandler(redis_service=service, dry_run=False)
    ctx = context_factory(state=build_state(gpu_uuids="gpu-001", gpu_model_count="A100:1"), verified={})
    ctx = ctx.model_copy(update={"gpu_anchor_holders_seen": {}, refused: False})

    await handler._persist_verification_data(
        miner_hotkey="hk", executor_id=EXECUTOR, verified_job_info={}, context=ctx, success=True
    )
    assert (await _record(service))["uuids"] == ""
    assert await service.redis.get(gpu_identity_pass_key(f"hk:{EXECUTOR}")) is None


@pytest.mark.asyncio
async def test_a_re_anchor_is_kept_when_a_later_check_fails_the_cycle(context_factory):
    """Regression: a re-anchor on a cycle failed later without a reset was dropped, so every cycle re-anchored."""
    service = _redis_service()
    service.publish = AsyncMock()
    handler = ResultHandler(redis_service=service, dry_run=False)
    await _cycle(service, handler, context_factory, uuids="gpu-001")

    _, ctx, record = await _cycle(service, handler, context_factory, uuids="gpu-002", later_check_fails=True)
    assert ctx.gpu_reanchor and record["uuids"] == "gpu-002" and record["failed"] == 1

    _, ctx, record = await _cycle(service, handler, context_factory, uuids="gpu-002", later_check_fails=True)
    assert not ctx.gpu_reanchor and record["uuids"] == "gpu-002" and record["failed"] == 2


@pytest.mark.asyncio
async def test_the_same_cards_under_another_model_name_are_reset_once_then_verified_as_they_are_now(context_factory):
    """Regression (DAH-6295): the reset kept the old model:count, so renamed cards failed every cycle."""
    service = _redis_service()
    service.publish = AsyncMock()
    handler = ResultHandler(redis_service=service, dry_run=False)
    await _cycle(service, handler, context_factory, uuids="gpu-001,gpu-002", model="B300 PC")

    ok, _, record = await _cycle(service, handler, context_factory, uuids="gpu-001,gpu-002", model="B300 AC")
    assert ok is False and record["spec"] == "B300 AC:2" and record["count"] == 0
    assert service.publish.await_count == 1

    ok, _, record = await _cycle(service, handler, context_factory, uuids="gpu-001,gpu-002", model="B300 AC")
    assert ok is True and record["spec"] == "B300 AC:2" and record["count"] == 1

    # a change back is reset again: every model change still costs a fresh audit
    ok, _, record = await _cycle(service, handler, context_factory, uuids="gpu-001,gpu-002", model="B300 PC")
    assert ok is False and record["spec"] == "B300 PC:2" and record["count"] == 0


@pytest.mark.asyncio
async def test_cards_added_to_an_idle_node_are_reset_once_then_verified_under_the_same_node(context_factory):
    """Regression: an idle node with GPUs added failed every cycle until its provider added it again as a new node."""
    from tests.test_rented_gpu_drop_check import _attest_ssh

    service = _redis_service()
    service.publish = AsyncMock()
    handler = ResultHandler(redis_service=service, dry_run=False)
    await _cycle(service, handler, context_factory, uuids="gpu-001,gpu-002")
    grown = "gpu-001,gpu-002,gpu-003,gpu-004"
    ssh = _attest_ssh([{"uuid": u, "cert_rc": 3} for u in grown.split(",")])

    ok, _, record = await _cycle(service, handler, context_factory, uuids=grown, ssh=ssh)
    assert ok is False and record["uuids"] == "gpu-001,gpu-002" and record["spec"].endswith(":4")

    for count in (1, 2):
        ok, _, record = await _cycle(service, handler, context_factory, uuids=grown, ssh=ssh)
        assert ok is True and record["uuids"] == grown and record["count"] == count
    assert service.publish.await_count == 1  # one reset for the whole change


@pytest.mark.asyncio
async def test_fewer_cards_verify_under_the_same_node_only_once_the_provider_said_so(context_factory):
    service = _redis_service()
    service.publish = AsyncMock()
    handler = ResultHandler(redis_service=service, dry_run=False)
    services = build_services(redis=service)
    await _cycle(service, handler, context_factory, uuids="gpu-001,gpu-002,gpu-003", services=services)

    for _ in range(2):  # a dropout: the anchor stays
        ok, _, record = await _cycle(service, handler, context_factory, uuids="gpu-001,gpu-002", services=services)
        assert ok is False and record["uuids"] == "gpu-001,gpu-002,gpu-003" and record["spec"].endswith(":3")

    await service.set(f"{GPUS_TAKEN_OUT_PREFIX}:{default_executor().uuid}", "1", ex=60)
    ok, _, record = await _cycle(service, handler, context_factory, uuids="gpu-001,gpu-002", services=services)
    assert ok is False and record["spec"].endswith(":2")
    ok, _, record = await _cycle(service, handler, context_factory, uuids="gpu-001,gpu-002", services=services)
    assert ok is True and record["uuids"] == "gpu-001,gpu-002"
    # that word covered this set only: losing another card later is a dropout
    ok, _, record = await _cycle(service, handler, context_factory, uuids="gpu-001", services=services)
    assert ok is False and record["uuids"] == "gpu-001,gpu-002" and record["spec"] == "A100:2"


@pytest.mark.asyncio
@pytest.mark.parametrize("other", ["gpu-003,gpu-004", "gpu-001,gpu-002,gpu-003"])
async def test_other_cards_of_another_model_never_verify_under_the_node(context_factory, other):
    """Another machine behind the node (a full set of other cards, another model) fails every cycle: the record
    keeps the node's model and cards, so it is never verified, listed or billed as the other model under this id."""
    service = _redis_service()
    service.publish = AsyncMock()
    handler = ResultHandler(redis_service=service, dry_run=False)
    await _cycle(service, handler, context_factory, uuids="gpu-001,gpu-002", model="H100")

    for cycle in (1, 2, 3):
        ok, _, record = await _cycle(service, handler, context_factory, uuids=other, model="B300")
        assert ok is False
        assert record["spec"] == "H100:2" and record["uuids"] == "gpu-001,gpu-002" and record["count"] == 0
        assert service.publish.await_count == cycle

    # the node's own cards back: verified again
    ok, _, record = await _cycle(service, handler, context_factory, uuids="gpu-001,gpu-002", model="H100")
    assert ok is True and record["spec"] == "H100:2" and record["count"] == 1


@pytest.mark.parametrize(
    "build",
    [PipelineFactory.build_checks, PipelineFactory.build_dry_run_checks, PipelineFactory.build_fast_path_checks],
)
def test_the_spec_change_check_runs_right_after_the_fingerprint_check(build):
    """DAH-7001 review: no check may fail the cycle between the fingerprint's re-anchor and the spec change decision."""
    kinds = [type(check) for check in build()]
    assert kinds.index(SpecChangeCheck) == kinds.index(GpuFingerprintCheck) + 1


@pytest.mark.asyncio
async def test_other_cards_of_another_model_stay_unverified_when_the_attestation_check_also_fails(context_factory):
    """DAH-7001 review: with the attestation check between the two, its fatal fail stopped the run before the spec
    change decision, the re-anchor onto the other cards was saved, and the next cycle took the model change for a
    rename (same cards) and verified the other model under the node."""
    service = _redis_service()
    service.publish = AsyncMock()
    handler = ResultHandler(redis_service=service, dry_run=False)
    await _cycle(service, handler, context_factory, uuids="gpu-001,gpu-002", model="H100")

    for _ in range(3):
        ok, _, record = await _cycle(
            service, handler, context_factory, uuids="gpu-003,gpu-004", model="B300", attestation_fails=True
        )
        assert ok is False and record["spec"] == "H100:2" and record["uuids"] == "gpu-001,gpu-002"
    ok, _, record = await _cycle(service, handler, context_factory, uuids="gpu-003,gpu-004", model="B300")
    assert ok is False and record["spec"] == "H100:2" and record["uuids"] == "gpu-001,gpu-002"


@pytest.mark.asyncio
async def test_other_cards_of_another_model_stay_unverified_when_the_run_ends_before_the_spec_change_decision(
    context_factory,
):
    """DAH-7001 review: the re-anchor onto other cards of another model was saved by any run that ended between the
    fingerprint check and the spec change decision; the next cycle then verified the other model under the node."""
    service = _redis_service()
    service.publish = AsyncMock()
    handler = ResultHandler(redis_service=service, dry_run=False)
    await _cycle(service, handler, context_factory, uuids="gpu-001,gpu-002", model="H100")

    ok, _, record = await _cycle(
        service, handler, context_factory, uuids="gpu-003,gpu-004", model="B300", ends_after_fingerprint=True
    )
    assert ok is False and record["spec"] == "H100:2" and record["uuids"] == "gpu-001,gpu-002"
    for _ in range(2):
        ok, _, record = await _cycle(service, handler, context_factory, uuids="gpu-003,gpu-004", model="B300")
        assert ok is False and record["spec"] == "H100:2" and record["uuids"] == "gpu-001,gpu-002"


# --- a re-anchor is saved only on a cycle whose two identity checks passed it


class _AttestationPasses:
    """GpuAttestationIdentityCheck passing a re-anchor: it clears the re-anchor on its side only."""

    check_id = GpuAttestationIdentityCheck.check_id
    fatal = True

    async def run(self, ctx):
        event = render_message(GpuAttestationIdentityMessages.OK, ctx=ctx, check_id=self.check_id, what={})
        updates = {"gpu_reanchor_identity_cleared": ctx.gpu_reanchor, "gpu_anchor_holders_seen": {}}
        return CheckResult(passed=True, event=event, updates=updates)


@pytest.mark.asyncio
async def test_a_reanchor_is_not_saved_when_the_spec_change_check_halts_the_cycle_first(context_factory):
    """One card listed twice: as many distinct cards as anchored (a re-anchor) but another model:count, so
    SpecChangeCheck halts the run before either identity check."""
    service = _redis_service()
    service.publish = AsyncMock()
    handler = ResultHandler(redis_service=service, dry_run=False)
    await _cycle(service, handler, context_factory, uuids="gpu-001,gpu-002")

    ok, ctx, record = await _cycle(service, handler, context_factory, uuids="gpu-003,gpu-004,gpu-004")
    assert ok is False and ctx.gpu_reanchor is True
    assert record["uuids"] == "gpu-001,gpu-002"


@pytest.mark.asyncio
async def test_a_reanchor_is_not_saved_when_the_attestation_check_ends_the_cycle(context_factory):
    service = _redis_service()
    service.publish = AsyncMock()
    handler = ResultHandler(redis_service=service, dry_run=False)
    await _cycle(service, handler, context_factory, uuids="gpu-001,gpu-002")

    ok, ctx, record = await _cycle(service, handler, context_factory, uuids="gpu-003,gpu-004", attestation_fails=True)
    assert ok is False and ctx.gpu_reanchor is True
    assert record["uuids"] == "gpu-001,gpu-002"


@pytest.mark.asyncio
@pytest.mark.parametrize("kernel_agrees", [True, False])
async def test_a_reanchor_is_saved_only_when_the_hardware_identity_check_passes_it_too(context_factory, kernel_agrees):
    from types import SimpleNamespace

    from neurons.validators.src.services.task.checks.hardware_identity import HardwareIdentityCheck

    from tests.test_hardware_identity_check import _stdout

    service = _redis_service()
    service.publish = AsyncMock()
    handler = ResultHandler(redis_service=service, dry_run=False)
    await _cycle(service, handler, context_factory, uuids="gpu-001,gpu-002")

    async def run(cmd, *args, **kwargs):
        return SimpleNamespace(exit_status=0, stdout=_stdout(), stderr="")

    verified = await service.get_verified_job_info("hk", EXECUTOR)
    ctx = context_factory(
        state=build_state(
            gpu_uuids="gpu-003,gpu-004",
            gpu_model_count="A100:2",
            # the kernel's own list: the new cards, or the old ones (NVML reports cards the kernel does not have)
            kernel_gpu_uuids=["gpu-003", "gpu-004"] if kernel_agrees else ["gpu-001", "gpu-002"],
            kernel_gpu_uuids_read_attempted=True,
        ),
        verified=verified,
        ssh=SimpleNamespace(run=run),
    )
    checks = [GpuFingerprintCheck(), SpecChangeCheck(), _AttestationPasses(), HardwareIdentityCheck()]
    ok, events, ctx = await Pipeline(checks, _Sink()).run(ctx)
    await handler._persist_verification_data(
        miner_hotkey="hk", executor_id=EXECUTOR, verified_job_info=verified, context=ctx, success=ok
    )
    assert ok is kernel_agrees and ctx.gpu_reanchor is True
    if not kernel_agrees:
        assert events[-1].what_we_saw["findings"] == ["gpu_sources_disagree"]
    assert (await _record(service))["uuids"] == ("gpu-003,gpu-004" if kernel_agrees else "gpu-001,gpu-002")


# --- the GPU anchor index: each anchored card names its node's record, kept with the anchor itself

OTHER = "22222222-2222-2222-2222-222222222222"


async def _holder(service, gpu_uuid):
    raw = await service.redis.get(f"gpu_anchor:holder:{gpu_uuid}")
    return raw.decode() if raw else None


@pytest.mark.asyncio
async def test_an_anchor_names_its_node_for_each_card_and_releases_the_cards_it_leaves(context_factory):
    service = _redis_service()
    service.publish = AsyncMock()
    handler = ResultHandler(redis_service=service, dry_run=False)
    await _cycle(service, handler, context_factory, uuids="gpu-001,gpu-002")
    assert [await _holder(service, u) for u in ("gpu-001", "gpu-002")] == [f"hk:{EXECUTOR}"] * 2

    # an honest node moving off its old cards: they are free for whoever gets them next
    await _cycle(service, handler, context_factory, uuids="gpu-003,gpu-004")
    assert [await _holder(service, u) for u in ("gpu-001", "gpu-002")] == [None, None]
    assert [await _holder(service, u) for u in ("gpu-003", "gpu-004")] == [f"hk:{EXECUTOR}"] * 2


async def _reanchor_result(service, context_factory, hotkey, executor_id, uuids, record, cleared=True):
    """The ResultHandler's result for a cycle whose identity checks cleared a re-anchor onto `uuids`, each seen free
    (`cleared` False: the identity check refused it, as a shadow cycle still passes)."""
    ctx = context_factory(
        executor=default_executor().model_copy(update={"uuid": executor_id}),
        miner_hotkey=hotkey,
        state=build_state(
            gpu_uuids=uuids,
            gpu_model_count=f"A100:{len(uuids.split(','))}",
            specs={"gpu": {"count": len(uuids.split(",")), "details": [{"uuid": u} for u in uuids.split(",")]}},
        ),
        verified=record,
        score=5.0,
        job_score=3.0,
        gpu_reanchor=True,
        gpu_reanchor_identity_cleared=cleared,
        gpu_reanchor_hardware_cleared=True,
        gpu_anchor_holders_seen={u: None for u in uuids.split(",")},
    )
    return await ResultHandler(redis_service=service, dry_run=False).handle_result(
        context=ctx,
        miner_info=SimpleNamespace(miner_hotkey=hotkey, job_batch_id="batch-1"),
        executor_info=ctx.executor,
        verified_job_info=record,
        log_text="x",
        success=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", [False, True], ids=["shadow", "enforce"])
async def test_the_node_losing_a_card_taken_in_the_same_cycle_keeps_its_old_anchor_and_scores_zero(
    context_factory, monkeypatch, enforce
):
    """Two nodes taking one fresh card in the same cycle: both checks saw it free; the second write finds another
    holder, keeps its old anchor (the next cycle's check refuses it) and its result scores 0 (shadow: unchanged)."""
    from core.config import settings

    monkeypatch.setattr(settings, "GPU_ATTESTATION_IDENTITY_ENFORCEMENT_ENABLED", enforce)
    service = _redis_service()
    service.publish = AsyncMock()
    await service.set_verified_job_info("hk", EXECUTOR, uuids="gpu-001", holders_seen={"gpu-001": None})
    await service.set_verified_job_info("hk2", OTHER, uuids="gpu-009", holders_seen={"gpu-009": None})
    first = await service.get_verified_job_info("hk", EXECUTOR)
    second = await service.get_verified_job_info("hk2", OTHER)

    winning = await _reanchor_result(service, context_factory, "hk", EXECUTOR, "gpu-005", first)
    losing = await _reanchor_result(service, context_factory, "hk2", OTHER, "gpu-005", second)
    assert (winning.score, winning.job_score) == (5.0, 3.0)
    if enforce:
        assert losing.score == 0 and losing.job_score == 0 and losing.log_status == "warning"
    else:
        assert (losing.score, losing.job_score) == (5.0, 3.0)
    # the result keeps the scrape for scoring and the checks; in every mode the lost set's specs are published as
    # None, so the backend keeps the stored node (and its rentals) and its GPU sync never takes the refused set
    assert winning.spec["gpu"] == losing.spec["gpu"] == {"count": 1, "details": [{"uuid": "gpu-005"}]}
    from services.machine_spec_publisher import published_spec

    assert published_spec(winning) == winning.spec
    assert published_spec(losing) is None
    # in every mode the lost write keeps the old anchor and adds nothing to the count the index build ranks records by
    after = await service.get_verified_job_info("hk2", OTHER)
    assert (after["uuids"], after["count"]) == (second["uuids"], second["count"])
    assert await _holder(service, "gpu-005") == f"hk:{EXECUTOR}"
    assert await _holder(service, "gpu-009") == f"hk2:{OTHER}"


@pytest.mark.asyncio
async def test_a_reanchor_the_identity_check_refused_keeps_its_score_and_publishes_no_specs(context_factory, monkeypatch):
    """Shadow: the identity check refused the new set but the cycle passes. The score is kept, the anchor stays on
    the old cards, and the backend is sent no specs, so its sync of the scored spec moves no pod onto the new set."""
    from core.config import settings
    from services.machine_spec_publisher import published_spec

    monkeypatch.setattr(settings, "GPU_ATTESTATION_IDENTITY_ENFORCEMENT_ENABLED", False)
    service = _redis_service()
    service.publish = AsyncMock()
    await service.set_verified_job_info("hk", EXECUTOR, uuids="gpu-001,gpu-002", holders_seen={})
    record = await service.get_verified_job_info("hk", EXECUTOR)

    result = await _reanchor_result(service, context_factory, "hk", EXECUTOR, "gpu-002,gpu-007", record, cleared=False)

    assert (result.score, result.job_score) == (5.0, 3.0)
    assert anchor_uuids(await _record(service)) == ["gpu-001", "gpu-002"]
    assert [d["uuid"] for d in result.spec["gpu"]["details"]] == ["gpu-002", "gpu-007"]
    assert published_spec(result) is None


@pytest.mark.asyncio
async def test_a_first_anchor_that_loses_its_claim_in_shadow_keeps_its_score_and_publishes_no_specs(
    context_factory, monkeypatch
):
    """A node with no anchor yet lists a card another node's write took in the same cycle: the write keeps no anchor
    for it. Shadow keeps the score, and the set's specs still never reach the backend's sync."""
    from core.config import settings
    from services.machine_spec_publisher import published_spec

    monkeypatch.setattr(settings, "GPU_ATTESTATION_IDENTITY_ENFORCEMENT_ENABLED", False)
    service = _redis_service()
    service.publish = AsyncMock()
    await service.set_verified_job_info("hk2", OTHER, uuids="gpu-005", holders_seen={"gpu-005": None})
    ctx = context_factory(
        executor=default_executor().model_copy(update={"uuid": EXECUTOR}),
        miner_hotkey="hk",
        state=build_state(
            gpu_uuids="gpu-005",
            gpu_model_count="A100:1",
            specs={"gpu": {"count": 1, "details": [{"uuid": "gpu-005"}]}},
        ),
        score=5.0,
        job_score=3.0,
        gpu_anchor_holders_seen={"gpu-005": None},
    )

    result = await ResultHandler(redis_service=service, dry_run=False).handle_result(
        context=ctx,
        miner_info=SimpleNamespace(miner_hotkey="hk", job_batch_id="batch-1"),
        executor_info=ctx.executor,
        verified_job_info={},
        log_text="x",
        success=True,
    )

    assert await _holder(service, "gpu-005") == f"hk2:{OTHER}"
    assert (result.score, result.job_score) == (5.0, 3.0)
    assert published_spec(result) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("updates", "published"),
    [
        ({"gpu_anchor_holders_seen": {"gpu-005": None}}, True),
        ({}, False),
        ({"gpu_anchor_holders_seen": {"gpu-005": None}, "hardware_identity_passed": False}, False),
    ],
    ids=["cleared", "identity-unread", "hardware-refused"],
)
async def test_a_first_anchor_publishes_its_specs_only_when_the_anchor_can_take_them(context_factory, updates, published):
    """A node with no anchor publishes the scraped cards only on a cycle whose identity pass read them and both
    identity verdicts passed: the same test the anchor write applies, so unverified cards never reach the sync."""
    from services.machine_spec_publisher import published_spec

    service = _redis_service()
    service.publish = AsyncMock()
    ctx = context_factory(
        executor=default_executor().model_copy(update={"uuid": EXECUTOR}),
        miner_hotkey="hk",
        state=build_state(
            gpu_uuids="gpu-005",
            gpu_model_count="A100:1",
            specs={"gpu": {"count": 1, "details": [{"uuid": "gpu-005"}]}},
        ),
        score=5.0,
        job_score=3.0,
        **updates,
    )

    result = await ResultHandler(redis_service=service, dry_run=False).handle_result(
        context=ctx,
        miner_info=SimpleNamespace(miner_hotkey="hk", job_batch_id="batch-1"),
        executor_info=ctx.executor,
        verified_job_info={},
        log_text="x",
        success=True,
    )

    assert anchor_uuids(await _record(service)) == (["gpu-005"] if published else [])
    assert (published_spec(result) is not None) is published


@pytest.mark.asyncio
async def test_a_failed_scrape_on_an_unanchored_node_still_publishes_its_spot_listing(context_factory):
    """A scrape that returned nothing lists no cards, so there is no refused set to hold back: the report's other
    fields (the Spot listing) still reach the platform."""
    from services.machine_spec_publisher import published_spec

    service = _redis_service()
    service.publish = AsyncMock()
    ctx = context_factory(
        executor=default_executor().model_copy(update={"uuid": EXECUTOR}),
        miner_hotkey="hk",
        state=build_state(
            specs=None,
            rented_data=RentedExecutorsResponse(executors={}, spot_executor_ids=[EXECUTOR]),
        ),
    )

    result = await ResultHandler(redis_service=service, dry_run=False).handle_result(
        context=ctx,
        miner_info=SimpleNamespace(miner_hotkey="hk", job_batch_id="batch-1"),
        executor_info=ctx.executor,
        verified_job_info={},
        log_text="x",
        success=False,
    )

    assert published_spec(result)["is_spot"] is True


@pytest.mark.asyncio
async def test_a_set_the_identity_check_refused_on_a_live_rental_keeps_its_score_and_publishes_no_specs(
    context_factory,
):
    """The refusal is not fatal on a live rental and turns gpu_reanchor off; the score stays, and the refused set's
    specs still never reach the backend's sync."""
    from services.machine_spec_publisher import published_spec

    service = _redis_service()
    service.publish = AsyncMock()
    ctx = context_factory(
        executor=default_executor().model_copy(update={"uuid": EXECUTOR}),
        miner_hotkey="hk",
        state=build_state(
            gpu_uuids="gpu-007",
            gpu_model_count="A100:1",
            specs={"gpu": {"count": 1, "details": [{"uuid": "gpu-007"}]}},
        ),
        score=5.0,
        job_score=3.0,
    )
    # the updates GpuAttestationIdentityCheck's refusal applies (test_gpu_attestation_identity_check._refused)
    ctx = ctx.model_copy(
        update={"gpu_reanchor": False, "gpu_attestation_identity_passed": False, "gpu_set_refused": True}
    )

    result = await ResultHandler(redis_service=service, dry_run=False).handle_result(
        context=ctx,
        miner_info=SimpleNamespace(miner_hotkey="hk", job_batch_id="batch-1"),
        executor_info=ctx.executor,
        verified_job_info={},
        log_text="x",
        success=False,
    )

    assert (result.score, result.job_score) == (5.0, 3.0)
    assert published_spec(result) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("holder_passes_again", "attested", "claimed"),
    [(False, True, "id-1"), (True, True, "id-1"), (True, False, "id-1"), (True, True, "id-2"), (True, True, None)],
    ids=["lapsed", "passed-again", "passed-again-unattested", "passed-again-other-card", "passed-again-claim-unattested"],
)
async def test_a_released_holder_seen_by_the_identity_check_is_taken_over_unless_it_passed_again_before_the_write(
    holder_passes_again, attested, claimed
):
    service = _redis_service()
    await service.set_verified_job_info("hk", EXECUTOR, uuids="gpu-001", holders_seen={})
    await service.set_verified_job_info("hk2", OTHER, uuids="gpu-009", holders_seen={})
    await service.redis.delete(
        f"gpu_identity:pass:hk:{EXECUTOR}"
    )  # the pass mark its anchor write set has lapsed
    if attested:
        await service.redis.set(f"gpu_identity:attested:hk:{EXECUTOR}", json.dumps({"gpu-001": ["id-1", FAR]}))
    record = await service.get_verified_job_info("hk2", OTHER)
    # the claimant's identity check read the holder's pass mark as expired; the holder passes before the write
    if holder_passes_again:
        await service.redis.set(f"gpu_identity:pass:hk:{EXECUTOR}", str(time.time()))
    # under another hotkey a pass holds only the physical card it attested: an unattested holder, or one whose
    # attestation shows another card under the UUID than the claimant's (or the claimant attested none), is taken over
    holds = holder_passes_again and attested and claimed == "id-1"
    lost = await service.set_verified_job_info(
        "hk2",
        OTHER,
        prev_info={**record, "uuids": ""},
        uuids="gpu-001",
        holders_seen={"gpu-001": f"hk:{EXECUTOR}"},
        attested={"gpu-001": claimed} if claimed else {},
    )
    # a claim that coexists with a live holder (its pass mark is back) leaves that holder's index entry in place
    assert await _holder(service, "gpu-001") == (f"hk:{EXECUTOR}" if holder_passes_again else f"hk2:{OTHER}")
    assert (await service.get_verified_job_info("hk2", OTHER))["uuids"] == ("gpu-009" if holds else "gpu-001")
    assert (await service.get_verified_job_info("hk", EXECUTOR))["uuids"] == "gpu-001"
    assert bool(lost) is holds  # a lost claim is reported to the result


@pytest.mark.asyncio
async def test_a_committed_reanchor_keeps_proof_for_the_cards_it_now_anchors_and_none_for_the_ones_it_left():
    service = _redis_service()
    await service.set_verified_job_info("hk", EXECUTOR, uuids="gpu-001", holders_seen={}, attested={"gpu-001": "id-1"})
    # the identity check of the re-anchoring cycle wrote proof for the whole verified set before the anchor write
    await service.redis.set(
        f"gpu_identity:attested:hk:{EXECUTOR}", json.dumps({"gpu-001": ["id-1", FAR], "gpu-002": ["id-2", FAR]})
    )
    record = await service.get_verified_job_info("hk", EXECUTOR)
    await service.set_verified_job_info(
        "hk",
        EXECUTOR,
        prev_info={**record, "uuids": ""},
        uuids="gpu-002",
        holders_seen={"gpu-002": None},
        attested={"gpu-001": "id-1", "gpu-002": "id-2"},
    )
    assert (await _record(service))["uuids"] == "gpu-002"
    assert await _proof_ids(service) == {"gpu-002": "id-2"}


@pytest.mark.asyncio
@pytest.mark.parametrize("held", [False, True], ids=["reset", "held-reset"])
async def test_a_reset_without_a_reanchor_keeps_the_anchor_written_after_it_read_the_record(held):
    """A reset read before another run re-anchored the node never restores the anchor it read."""
    service = _redis_service()
    await service.set_verified_job_info("hk", EXECUTOR, uuids="gpu-001", holders_seen={}, attested={"gpu-001": "id-1"})
    stale = await service.get_verified_job_info("hk", EXECUTOR)
    record = await service.get_verified_job_info("hk", EXECUTOR)
    await service.set_verified_job_info(
        "hk",
        EXECUTOR,
        prev_info={**record, "uuids": ""},
        uuids="gpu-002",
        holders_seen={"gpu-002": None},
        attested={"gpu-002": "id-2"},
    )
    assert (await _record(service))["uuids"] == "gpu-002"

    await service.clear_verified_job_info("hk", EXECUTOR, prev_info=stale, held=held)

    assert (await _record(service))["uuids"] == "gpu-002"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["failed-pass", "reset"])
async def test_a_reanchor_on_a_failed_cycle_rewrites_the_proof_for_the_cards_it_now_anchors(path):
    service = _redis_service()
    await service.set_verified_job_info(
        "hk", EXECUTOR, uuids="gpu-001,gpu-002", holders_seen={}, attested={"gpu-001": "id-1", "gpu-002": "id-2"}
    )
    record = await service.get_verified_job_info("hk", EXECUTOR)
    attested = {"gpu-001": "id-1b", "gpu-003": "id-3"}  # this cycle's identities for the new set {a, c}
    if path == "failed-pass":
        await service.set_verified_job_info(
            "hk",
            EXECUTOR,
            prev_info={**record, "uuids": ""},
            success=False,
            uuids="gpu-001,gpu-003",
            holders_seen={"gpu-003": None},
            attested=attested,
        )
    else:
        await service.clear_verified_job_info(
            "hk",
            EXECUTOR,
            prev_info=record,
            reanchor_uuids="gpu-001,gpu-003",
            holders_seen={"gpu-003": None},
            attested=attested,
        )
    assert anchor_uuids(await _record(service)) == ["gpu-001", "gpu-003"]
    # the pass mark is not renewed, but the proof follows the committed anchor: none for the card it left, and none
    # for the card it took, whose pins only a passing write commits
    assert await _proof_ids(service) == {"gpu-001": "id-1b"}
    # the pass mark is the last pass's: it holds the card that pass anchored, not the one this write took
    mark = (await service.redis.get(f"gpu_identity:pass:hk:{EXECUTOR}")).decode()
    assert holder_still_held(f"hk:{EXECUTOR}", mark, f"hk:{OTHER}", "gpu-001", None, None)
    assert not holder_still_held(f"hk:{EXECUTOR}", mark, f"hk:{OTHER}", "gpu-003", None, None)


@pytest.mark.asyncio
async def test_the_index_builds_pass_mark_holds_only_the_cards_the_record_anchored_at_the_build():
    service = _redis_service()
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, f"hk:{EXECUTOR}", json.dumps({"count": 5, "uuids": "gpu-001,gpu-002"}))
    assert await service.backfill_gpu_anchor_holders()
    record = await service.get_verified_job_info("hk", EXECUTOR)
    # a failed cycle inside the build mark's TTL re-anchors onto a card the record never had
    await service.set_verified_job_info(
        "hk",
        EXECUTOR,
        prev_info={**record, "uuids": ""},
        success=False,
        uuids="gpu-001,gpu-003",
        holders_seen={"gpu-003": None},
    )
    mark = (await service.redis.get(gpu_identity_pass_key(f"hk:{EXECUTOR}"))).decode()
    assert holder_still_held(f"hk:{EXECUTOR}", mark, f"hk:{OTHER}", "gpu-001", None, None)
    assert not holder_still_held(f"hk:{EXECUTOR}", mark, f"hk:{OTHER}", "gpu-003", None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["unattested", "expired", "contradicted"])
async def test_a_pass_that_cannot_attest_an_anchored_card_keeps_its_last_proof_until_that_proof_expires(case):
    service = _redis_service()
    await service.set_verified_job_info(
        "hk", EXECUTOR, uuids="gpu-001,gpu-002", holders_seen={}, attested={"gpu-001": "id-1", "gpu-002": "id-2"}
    )
    before = json.loads(await service.redis.get(f"gpu_identity:attested:hk:{EXECUTOR}"))
    if case == "expired":
        before["gpu-002"][1] = int(time.time()) - 1
        await service.redis.set(f"gpu_identity:attested:hk:{EXECUTOR}", json.dumps(before))
    record = await service.get_verified_job_info("hk", EXECUTOR)
    # a passing cycle where gpu-002 attested nothing (e.g. CC off for a cycle): no identity for it this time;
    # "contradicted": the check verified another card under gpu-002 (a pin finding keeps it out of the proof)
    await service.set_verified_job_info(
        "hk", EXECUTOR, prev_info=record, uuids="gpu-001,gpu-002", holders_seen={"gpu-001": None, "gpu-002": None},
        attested={"gpu-001": "id-1"},
        claimed={"gpu-001": "id-1", **({"gpu-002": "id-9"} if case == "contradicted" else {})},
    )
    after = json.loads(await service.redis.get(f"gpu_identity:attested:hk:{EXECUTOR}"))
    if case != "unattested":
        assert "gpu-002" not in after
    else:
        # the card keeps its last proof with its original expiry: still held against a claim of the same card
        assert after["gpu-002"] == before["gpu-002"]
        raw = await service.redis.get(f"gpu_identity:attested:hk:{EXECUTOR}")
        assert holder_still_held(f"hk:{EXECUTOR}", str(time.time()), f"hk2:{OTHER}", "gpu-002", raw.decode(), "id-2")


@pytest.mark.asyncio
@pytest.mark.parametrize("write", ["failed", "reset"])
async def test_a_contradicted_proof_is_dropped_by_a_failed_cycle_and_blocks_no_claim_of_the_card_it_named(write):
    service = _redis_service()
    await service.set_verified_job_info(
        "hk", EXECUTOR, uuids="gpu-001,gpu-002", holders_seen={}, attested={"gpu-001": "id-1", "gpu-002": "id-2"}
    )
    before = json.loads(await service.redis.get(f"gpu_identity:attested:hk:{EXECUTOR}"))
    pass_mark = await service.redis.get(gpu_identity_pass_key(f"hk:{EXECUTOR}"))
    record = await service.get_verified_job_info("hk", EXECUTOR)
    # the holder's check verified another card under gpu-002, then a later check failed the cycle
    own = {"gpu-001": f"hk:{EXECUTOR}", "gpu-002": f"hk:{EXECUTOR}"}
    identities = dict(attested={"gpu-001": "id-1"}, claimed={"gpu-001": "id-1", "gpu-002": "id-9"})
    if write == "failed":
        await service.set_verified_job_info(
            "hk", EXECUTOR, prev_info=record, success=False, holders_seen=own, **identities
        )
    else:
        await service.clear_verified_job_info("hk", EXECUTOR, prev_info=record, holders_seen=own, **identities)
    # the contradicted entry goes; nothing is renewed: the other entry keeps its expiry, the pass mark its time
    assert json.loads(await service.redis.get(f"gpu_identity:attested:hk:{EXECUTOR}")) == {"gpu-001": before["gpu-001"]}
    assert await service.redis.get(gpu_identity_pass_key(f"hk:{EXECUTOR}")) == pass_mark
    # the node now attesting id-2 under gpu-002 is not held off by the proof the holder's own check contradicted
    await service.set_verified_job_info("hk2", OTHER, uuids="gpu-009", holders_seen={})
    other = await service.get_verified_job_info("hk2", OTHER)
    lost = await service.set_verified_job_info(
        "hk2",
        OTHER,
        prev_info={**other, "uuids": ""},
        uuids="gpu-002",
        holders_seen={"gpu-002": f"hk:{EXECUTOR}"},
        attested={"gpu-002": "id-2"},
    )
    assert lost is False
    assert (await service.get_verified_job_info("hk2", OTHER))["uuids"] == "gpu-002"


@pytest.mark.asyncio
async def test_a_claim_whose_card_has_a_pin_finding_is_still_held_by_the_live_holder_of_that_card():
    service = _redis_service()
    await service.set_verified_job_info("hk", EXECUTOR, uuids="gpu-001", holders_seen={}, attested={"gpu-001": "id-1"})
    await service.set_verified_job_info("hk2", OTHER, uuids="gpu-009", holders_seen={})
    record = await service.get_verified_job_info("hk2", OTHER)
    # the claimant's identity check verified id-1 under gpu-001 and saw the hold; a pin finding keeps the card out of
    # the proof it may store, not out of the identity the write compares the claim with
    lost = await service.set_verified_job_info(
        "hk2",
        OTHER,
        prev_info={**record, "uuids": ""},
        uuids="gpu-001",
        holders_seen={"gpu-001": f"hk:{EXECUTOR}"},
        attested={},
        claimed={"gpu-001": "id-1"},
    )
    assert lost is True
    assert (await service.get_verified_job_info("hk2", OTHER))["uuids"] == "gpu-009"
    assert await _holder(service, "gpu-001") == f"hk:{EXECUTOR}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("free", "other_anchors", "other_passed", "write", "after"),
    [
        (False, True, True, "pass", "other"),
        (False, True, False, "pass", "own"),
        (False, False, True, "pass", "own"),
        (False, False, False, "pass", "own"),
        # released (pass lapsed), but this cycle did not pass on the card with the check reading that holder
        *[(False, True, False, w, "other") for w in ("no-identity-pass", "other-holder-seen", "failed", "reset",
                                                    "held-reset")],
        # a free entry, the node's earlier pass mark still fresh: taken only on a pass that read it free
        (True, False, False, "pass", "own"),
        *[(True, False, False, w, None) for w in ("no-identity-pass", "failed", "reset")],
    ],
    ids=["live", "pass-lapsed", "record-moved", "gone", "no-identity-pass", "other-holder-seen", "failed", "reset",
         "held-reset", "free-pass", "free-no-identity-pass", "free-failed", "free-reset"],
)
async def test_a_node_keeping_its_anchor_reclaims_only_a_released_or_free_entry_on_a_pass_that_read_it(
    free, other_anchors, other_passed, write, after
):
    service = _redis_service()
    if free:
        await service.redis.set(f"gpu_identity:pass:hk:{EXECUTOR}", str(time.time()))
    else:
        await service.redis.set("gpu_anchor:holder:gpu-001", f"hk2:{OTHER}")
    if other_anchors:
        await service.redis.hset(VERIFIED_JOB_COUNT_KEY, f"hk2:{OTHER}", json.dumps({"count": 2, "uuids": "gpu-001"}))
    if other_passed:
        await service.redis.set(f"gpu_identity:pass:hk2:{OTHER}", str(time.time()))
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, f"hk:{EXECUTOR}", json.dumps({"count": 3, "uuids": "gpu-001"}))
    record = await service.get_verified_job_info("hk", EXECUTOR)
    seen = {"gpu-001": None if free else f"hk2:{OTHER}"}
    if write == "pass":
        await service.set_verified_job_info("hk", EXECUTOR, prev_info=record, uuids="gpu-001", holders_seen=seen)
        assert (await service.get_verified_job_info("hk", EXECUTOR))["count"] == 4
    elif write == "no-identity-pass":
        await service.set_verified_job_info("hk", EXECUTOR, prev_info=record, uuids="gpu-001")
    elif write == "other-holder-seen":
        await service.set_verified_job_info(
            "hk", EXECUTOR, prev_info=record, uuids="gpu-001", holders_seen={"gpu-001": None}
        )
    elif write == "failed":
        await service.set_verified_job_info(
            "hk", EXECUTOR, prev_info=record, success=False, uuids="gpu-001", holders_seen=seen
        )
    else:
        await service.clear_verified_job_info(
            "hk", EXECUTOR, prev_info=record, held=write == "held-reset", holders_seen=seen
        )
    # a live holder keeps its entry; a released or free one moves only to an anchor that passed with the check reading it
    assert await _holder(service, "gpu-001") == {"other": f"hk2:{OTHER}", "own": f"hk:{EXECUTOR}", None: None}[after]


@pytest.mark.asyncio
async def test_a_passing_anchor_writes_pins_only_for_the_cards_it_holds_after_the_write():
    service = _redis_service()
    # gpu-001 coexists: this record anchors it, the index names another live holder; gpu-002 is free
    await service.redis.set("gpu_anchor:holder:gpu-001", f"hk2:{OTHER}")
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, f"hk2:{OTHER}", json.dumps({"count": 2, "uuids": "gpu-001"}))
    await service.redis.set(f"gpu_identity:pass:hk2:{OTHER}", str(time.time()))
    await service.redis.hset(
        VERIFIED_JOB_COUNT_KEY, f"hk:{EXECUTOR}", json.dumps({"count": 3, "uuids": "gpu-001,gpu-002"})
    )
    record = await service.get_verified_job_info("hk", EXECUTOR)
    pins = {
        "gpu_identity:uuid:gpu-001": [None, "id-1"],
        "gpu_identity:id:id-1": [None, "gpu-001"],
        "gpu_identity:hw:gpu-001": [None, '{"serial": "S1"}'],
        "gpu_identity:serial:S1": [None, "gpu-001"],
        "gpu_identity:uuid:gpu-002": [None, "id-2"],
        "gpu_identity:id:id-2": [None, "gpu-002"],
    }
    await service.set_verified_job_info(
        "hk",
        EXECUTOR,
        prev_info=record,
        uuids="gpu-001,gpu-002",
        holders_seen={"gpu-001": f"hk2:{OTHER}", "gpu-002": None},
        pins=pins,
        attested={"gpu-001": "id-1", "gpu-002": "id-2"},
    )
    assert await _proof_ids(service) == {"gpu-002": "id-2"}
    assert await _holder(service, "gpu-001") == f"hk2:{OTHER}"
    # the live holder's card gets none of this record's pins; the card this record holds gets its own
    written = {k for k in pins if await service.redis.get(k) is not None}
    assert written == {"gpu_identity:uuid:gpu-002", "gpu_identity:id:id-2"}


@pytest.mark.asyncio
async def test_a_reanchor_from_a_placeholder_only_anchor_checks_the_cards_uuid_binding(monkeypatch):
    from core.config import settings

    monkeypatch.setattr(settings, "GPU_ATTESTATION_IDENTITY_ENFORCEMENT_ENABLED", False)
    service = _redis_service()
    placeholder = "GPU-11111111-1111-1111-1111-111111111111"
    await service.redis.hset(
        VERIFIED_JOB_COUNT_KEY, f"hk:{EXECUTOR}", json.dumps({"count": 3, "uuids": placeholder})
    )
    # written after the check read it: gpu-009 is now bound to another card
    await service.redis.set("gpu_identity:uuid:gpu-009", "another-card")
    record = await service.get_verified_job_info("hk", EXECUTOR)
    await service.clear_verified_job_info(
        "hk",
        EXECUTOR,
        prev_info=record,
        reanchor_uuids="gpu-009",
        holders_seen={"gpu-009": None},
        attested={"gpu-009": "id-9"},
    )
    # a stored anchor, even a filler one, is a re-anchor: the conflicting binding keeps it
    assert (await _record(service))["uuids"] == placeholder


@pytest.mark.asyncio
async def test_the_index_build_indexes_existing_anchors_once_and_logs_each_pair_of_records_once(caplog):
    service = _redis_service()
    third = "33333333-3333-3333-3333-333333333333"
    filler = "gpu-11111111-1111-1111-1111-111111111111"
    records = {
        f"hk:{EXECUTOR}": {"count": 9, "uuids": "gpu-001,gpu-002"},
        f"hk2:{OTHER}": {"count": 2, "uuids": "gpu-001,gpu-002,gpu-003"},
        f"hk3:{third}": {"count": 1, "uuids": f"gpu-004,{filler}"},
    }
    for field, record in records.items():
        await service.redis.hset(VERIFIED_JOB_COUNT_KEY, field, json.dumps(record))
    await service.redis.set("gpu_anchor:holder:gpu-004", f"hk:{EXECUTOR}")  # written by a live anchor write since

    with caplog.at_level("WARNING"):
        await service.backfill_gpu_anchor_holders()
        await service.backfill_gpu_anchor_holders()  # built: does nothing
    assert await _holder(service, filler) is None
    assert [await _holder(service, u) for u in ("gpu-001", "gpu-002", "gpu-003", "gpu-004")] == [
        f"hk:{EXECUTOR}",
        f"hk:{EXECUTOR}",  # the record verified longest holds a card two anchor
        f"hk2:{OTHER}",
        f"hk:{EXECUTOR}",
    ]
    conflicts = [r for r in caplog.records if "GPU anchored by two nodes" in r.getMessage()]
    # one line per pair of records, with the cards they share and the executor ids only
    assert len(conflicts) == 1
    assert conflicts[0].msg.extra == {"executor_uuids": [EXECUTOR, OTHER], "gpu_uuids": ["gpu-001", "gpu-002"]}
    for field in records:
        assert await service.redis.get(f"gpu_identity:pass:{field}")
    assert await service.redis.get("gpu_anchor:holders_built") == b"1"


@pytest.mark.asyncio
async def test_the_index_build_gives_a_card_two_records_anchor_to_the_one_anchored_first():
    service = _redis_service()
    await service.redis.hset(
        VERIFIED_JOB_COUNT_KEY, f"hk:{EXECUTOR}", json.dumps({"count": 1, "uuids": "gpu-001", "anchored_at": 100})
    )
    await service.redis.hset(
        VERIFIED_JOB_COUNT_KEY, f"hk2:{OTHER}", json.dumps({"count": 40, "uuids": "gpu-001", "anchored_at": 200})
    )
    await service.backfill_gpu_anchor_holders()
    assert await _holder(service, "gpu-001") == f"hk:{EXECUTOR}"


@pytest.mark.asyncio
async def test_a_set_anchor_carries_the_time_it_was_set_until_it_moves():
    service = _redis_service()
    await service.set_verified_job_info("hk", EXECUTOR, uuids="gpu-001", holders_seen={})
    first = await service.get_verified_job_info("hk", EXECUTOR)
    assert first["anchored_at"] > 0
    await service.set_verified_job_info("hk", EXECUTOR, prev_info=first, uuids="gpu-001")
    assert (await service.get_verified_job_info("hk", EXECUTOR))["anchored_at"] == first["anchored_at"]


# --- a node is its whole verified record: another hotkey listing the same executor id never takes its cards


@pytest.mark.asyncio
async def test_the_same_executor_id_under_another_hotkey_never_takes_the_index():
    service = _redis_service()
    await service.set_verified_job_info("hk", EXECUTOR, uuids="gpu-001", holders_seen={"gpu-001": None})
    # the identity check refused that claim, so the write gets no holder it read: the anchor stays off the card
    await service.set_verified_job_info("hk2", EXECUTOR, uuids="gpu-001", holders_seen={})
    assert (await service.get_verified_job_info("hk2", EXECUTOR)).get("uuids", "") == ""
    assert await _holder(service, "gpu-001") == f"hk:{EXECUTOR}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("listed", "own", "moved"),
    [
        ("hk", None, True),  # the listed owner gets the record, its index entries and its pass mark
        (None, None, False),  # a cycle without the listing moves nothing
        ("other-hk", None, False),  # nor does another hotkey under the same executor id
        (
            "hk",
            {"count": 1, "uuids": "gpu-009"},
            False,
        ),  # a record already under the hotkey is kept, never merged
    ],
    ids=["listed", "unlisted", "other-hotkey", "own-record-kept"],
)
async def test_a_record_from_before_the_per_hotkey_key_moves_only_to_its_listed_owner_without_one(
    listed, own, moved
):
    from services.redis_service import GPU_HOLDER_RELEASE_SECONDS

    service = _redis_service()
    bare = {"count": 5, "uuids": "gpu-001,gpu-002"}
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, EXECUTOR, json.dumps(bare))
    if own:
        await service.redis.hset(VERIFIED_JOB_COUNT_KEY, f"hk:{EXECUTOR}", json.dumps(own))
    await service.backfill_gpu_anchor_holders()
    assert await _holder(service, "gpu-001") == EXECUTOR
    mark = await service.redis.get(f"gpu_identity:pass:{EXECUTOR}")
    record = await service.get_verified_job_info("hk", EXECUTOR, listed_owner_hotkey=listed)
    owner = f"hk:{EXECUTOR}" if moved else EXECUTOR
    assert [await _holder(service, u) for u in ("gpu-001", "gpu-002")] == [owner] * 2
    assert (await service.redis.hget(VERIFIED_JOB_COUNT_KEY, EXECUTOR) is None) is moved
    if moved:
        assert record == bare
        # the pass mark moves with the time it has left, so a move never extends the hold
        assert await service.redis.get(f"gpu_identity:pass:{owner}") == mark
        assert (
            0
            < await service.redis.pttl(f"gpu_identity:pass:{owner}")
            <= GPU_HOLDER_RELEASE_SECONDS * 1000
        )
        assert await service.redis.get(f"gpu_identity:pass:{EXECUTOR}") is None
    else:
        assert record == (own or {})


# --- the index write is one watched transaction with the record


@pytest.mark.asyncio
async def test_another_index_write_between_watch_and_exec_aborts_and_the_retry_keeps_the_old_anchor():
    from unittest.mock import patch

    from redis.asyncio.client import Pipeline as AioPipeline

    server = FakeServer()
    service = _redis_service()
    service.redis = FakeRedis(server=server)
    other_client = FakeRedis(server=server)
    await service.set_verified_job_info("hk", EXECUTOR, uuids="gpu-001", holders_seen={"gpu-001": None})
    record = await service.get_verified_job_info("hk", EXECUTOR)

    original = AioPipeline.mget
    calls = []

    async def interleaving_mget(self, keys, *args):
        result = await original(self, keys, *args)
        calls.append(list(keys))
        if len(calls) == 1:
            # another node's anchor write commits between this transaction's WATCH and its EXEC
            await other_client.set("gpu_anchor:holder:gpu-005", f"hk2:{OTHER}")
        return result

    with patch.object(AioPipeline, "mget", interleaving_mget):
        await service.set_verified_job_info(
            "hk", EXECUTOR, prev_info={**record, "uuids": ""}, uuids="gpu-005", holders_seen={"gpu-005": None}
        )
    holder_reads = [keys for keys in calls if keys[0].startswith("gpu_anchor:holder:")]
    assert len(holder_reads) == 2  # EXEC aborted once, then the transaction read again
    assert (await service.get_verified_job_info("hk", EXECUTOR))["uuids"] == "gpu-001"
    assert await _holder(service, "gpu-005") == f"hk2:{OTHER}"
    assert await _holder(service, "gpu-001") == f"hk:{EXECUTOR}"


@pytest.mark.asyncio
async def test_a_read_only_verdict_does_not_stand_when_a_watched_key_changes_before_exec():
    from unittest.mock import patch

    from redis.asyncio.client import Pipeline as AioPipeline

    from services.redis_service import ReadChanged, RedisWrites

    server = FakeServer()
    service = _redis_service()
    service.redis = FakeRedis(server=server)
    other_client = FakeRedis(server=server)
    original = AioPipeline.mget

    async def interleaving_mget(self, keys, *args):
        result = await original(self, keys, *args)
        # another node's write lands after the re-read, before the transaction ends
        await other_client.set("gpu_anchor:holder:gpu-001", f"hk2:{OTHER}")
        return result

    with patch.object(AioPipeline, "mget", interleaving_mget), pytest.raises(ReadChanged):
        await service.write_atomically(RedisWrites().unchanged({"gpu_anchor:holder:gpu-001": None}))


@pytest.mark.asyncio
@pytest.mark.parametrize("between", ["second_holder_passes", "first_holder_moves_off", "first_holder_mark_expires"])
async def test_a_holder_change_between_the_pass_read_and_the_commit_aborts_it_and_the_retry_decides_the_whole_set(
    between,
):
    from unittest.mock import patch

    from redis.asyncio.client import Pipeline as AioPipeline

    server = FakeServer()
    service = _redis_service()
    service.redis = FakeRedis(server=server)
    other = FakeRedis(server=server)
    h1, h2 = "hk-1:e1", "hk-2:e2"
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, h1, json.dumps({"uuids": "gpu-a"}))
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, h2, json.dumps({"uuids": "gpu-b"}))
    await service.redis.set("gpu_anchor:holder:gpu-a", h1)
    await service.redis.set("gpu_anchor:holder:gpu-b", h2)
    # holders under other hotkeys: each attested its card, so a live pass mark holds it
    await service.redis.set(f"gpu_identity:attested:{h1}", json.dumps({"gpu-a": ["id-a", FAR]}))
    await service.redis.set(f"gpu_identity:attested:{h2}", json.dumps({"gpu-b": ["id-b", FAR]}))
    if between == "first_holder_mark_expires":
        await service.redis.set(f"gpu_identity:pass:{h1}", str(time.time()))
    await service.set_verified_job_info("hk-3", "e3", uuids="gpu-c", holders_seen={"gpu-c": None})
    record = await service.get_verified_job_info("hk-3", "e3")
    original = AioPipeline.mget
    pass_reads = []

    async def interleaving_mget(self, keys, *args):
        result = await original(self, keys, *args)
        if keys[0].startswith("gpu_identity:pass:"):
            pass_reads.append(list(keys))
            if len(pass_reads) == 1:  # another client commits between this transaction's pass read and its EXEC
                if between == "second_holder_passes":
                    await other.set(f"gpu_identity:pass:{h2}", str(time.time()))
                elif between == "first_holder_moves_off":
                    # as every record write: the record and its version key in one transaction
                    async with other.pipeline(transaction=True) as pipe:
                        queue_record_write(pipe, h1, json.dumps({"uuids": "gpu-z"}))
                        await pipe.execute()
                else:
                    await other.delete(f"gpu_identity:pass:{h1}")
        return result

    with patch.object(AioPipeline, "mget", interleaving_mget):
        lost = await service.set_verified_job_info(
            "hk-3",
            "e3",
            prev_info={**record, "uuids": ""},
            uuids="gpu-a,gpu-b",
            holders_seen={"gpu-a": h1, "gpu-b": h2},
            attested={"gpu-a": "id-a", "gpu-b": "id-b"},
        )
    assert len(pass_reads) == 2  # EXEC aborted once, the retry read again
    after = await service.get_verified_job_info("hk-3", "e3")
    if between == "second_holder_passes":  # one card still held: none of the set moves
        assert lost is True and after["uuids"] == "gpu-c"
        assert [await _holder(service, u) for u in ("gpu-a", "gpu-b", "gpu-c")] == [h1, h2, "hk-3:e3"]
    else:  # both released by the retry's read: the whole set moves
        assert lost is False and set(after["uuids"].split(",")) == {"gpu-a", "gpu-b"}
        assert [await _holder(service, u) for u in ("gpu-a", "gpu-b", "gpu-c")] == ["hk-3:e3", "hk-3:e3", None]


# --- an index entry written from a snapshot older than its record's move holds nothing


@pytest.mark.asyncio
async def test_an_index_build_from_a_snapshot_older_than_a_move_leaves_the_card_free():
    service = _redis_service()
    await service.set_verified_job_info("hk", EXECUTOR, uuids="gpu-001", holders_seen={})
    snapshot = await service.redis.hgetall(VERIFIED_JOB_COUNT_KEY)
    record = await service.get_verified_job_info("hk", EXECUTOR)
    await service.set_verified_job_info(
        "hk", EXECUTOR, prev_info={**record, "uuids": ""}, uuids="gpu-002", holders_seen={"gpu-002": None}
    )
    await service.redis.delete("gpu_anchor:holders_built")
    service.redis.hgetall = AsyncMock(return_value=snapshot)  # the build read the records before the move
    await service.backfill_gpu_anchor_holders()
    assert await _holder(service, "gpu-001") == f"hk:{EXECUTOR}"  # an entry its record no longer backs
    # the identity check reads that entry as no holder (its record anchors gpu-002), so the next node takes the card
    await service.set_verified_job_info("hk2", OTHER, uuids="gpu-001", holders_seen={"gpu-001": f"hk:{EXECUTOR}"})
    assert (await service.get_verified_job_info("hk2", OTHER))["uuids"] == "gpu-001"
    assert await _holder(service, "gpu-001") == f"hk2:{OTHER}"
