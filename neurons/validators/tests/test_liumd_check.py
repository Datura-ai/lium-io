"""Behaviour of the liumd check: enforce is fail-closed, shadow never fails, and the cadence holds."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import services.task.checks.liumd_verify as liumd
from core.config import settings
from datura.requests.validator_requests import VerifyXStep
from services.executor_api_client import LiumdAnswer, LiumdUnavailable, StepEvidence
from services.liumd_exec_client import LiumdRefusal
from services.matrix_validation_service import AllCardsPlan, _not_probed
from services.redis_service import kept_pull_key
from services.task.checks.liumd_verify import LiumdVerifyCheck

from tests.helpers import FakeRedis, build_context_config, build_services, build_state, make_context

SPECS = {"gpu": {"count": 1, "details": [{"uuid": "GPU-1", "name": "H100", "capacity": 81559}]}}
CHAIN_OK = {"version": "lium-chain/1"}


def _step(
    status: str = "ok", stdout: str | None = "RESULT", data: dict | None = None
) -> StepEvidence:
    return StepEvidence(status=status, stdout=stdout, ms=5, data=data or {})


def _answer(intent, steps: dict[str, StepEvidence], *, specs=SPECS, chain=CHAIN_OK) -> LiumdAnswer:
    return LiumdAnswer(
        nonce=intent["nonce"],
        executor_uuid=intent["executor_uuid"],
        executor_version="4.1.0",
        elapsed_ms=5,
        deadline_hit=False,
        steps=steps,
        round_trip_ms=6,
        raw_specs=specs,
        chain=chain,
    )


class _StubClient:
    def __init__(self, answers):
        self.answers = list(answers)
        self.intents: list[dict] = []

    async def run(self, ssh, intent):
        self.intents.append(intent)
        answer = self.answers.pop(0)
        return answer(intent) if callable(answer) else answer


def _context(*, validation=None, keypair=object(), redis=None):
    services = {"validation": validation}
    if redis is not None:
        services["redis"] = redis
    return make_context(
        services=build_services(**services),
        config=build_context_config(validator_keypair=keypair),
        state=build_state(specs=SPECS),
    )


def _challenge(card_index: int | None = None) -> SimpleNamespace:
    # one card's challenge: MatmulStep reads dim_n/dim_k/seed/cipher_text, close() is called once
    return SimpleNamespace(
        params=SimpleNamespace(dim_n=10, dim_k=10, seed=card_index or 1, cipher_text=f"c{card_index or 0}"),
        close=lambda: None,
    )


def _two_cards() -> AllCardsPlan:
    return AllCardsPlan(
        gpu_model="H100",
        sized_vram_mb=1000,
        card_uuids=["GPU-1", "GPU-2"],
        challenges=[_challenge(1), _challenge(2)],
    )


def _cards_answer(intent) -> LiumdAnswer:
    return _answer(
        intent,
        {
            "matmul": _step(
                data={
                    "per_card": [
                        {"card_index": 0, "status": "ok", "stdout": "a", "exit_status": 0},
                        {"card_index": 1, "status": "ok", "stdout": "b", "exit_status": 0},
                    ],
                    "timing": {"wall_clock_ms": 1},
                }
            )
        },
    )


def _primary_answer(intent) -> LiumdAnswer:
    return _answer(intent, {"matmul": _step()})


@pytest.fixture(autouse=True)
def _flags(monkeypatch):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_MATMUL", "off")
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_VERIFYX", "off")
    monkeypatch.setattr(settings, "LIUMD_SHADOW_EVERY_N_CYCLES", 4)
    monkeypatch.setattr(settings, "LIUMD_ENFORCE_VERIFYX_TIMEOUT_SECONDS", 210)
    monkeypatch.setattr(settings, "LIUMD_SHADOW_VERIFYX_TIMEOUT_SECONDS", 210)
    # the tests below exercise the check's own paths; the answer's chain and specs are separate checks
    monkeypatch.setattr(liumd, "chain_problem", lambda **_: None)
    monkeypatch.setattr(
        LiumdVerifyCheck, "_specs_problem", staticmethod(lambda ctx, answer: None)
    )


def _matmul_validation(cards: AllCardsPlan | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        prepare_matmul_challenge=MagicMock(return_value=_challenge()),
        prepare_all_cards=MagicMock(return_value=cards),
        judge_card_output=lambda index, *args, **kwargs: {
            "card_index": index,
            "ok": True,
            "reason": "",
        },
        judge_all_cards=MagicMock(return_value=SimpleNamespace(passed=True, failure_reason="")),
        all_cards_failure=MagicMock(return_value=None),
        judge_primary=MagicMock(return_value=SimpleNamespace(success=True, metrics={})),
    )


@pytest.mark.asyncio
async def test_enforce_fails_closed_on_a_refusal(monkeypatch):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_MATMUL", "enforce")
    ctx = _context(validation=_matmul_validation())
    refusal = LiumdRefusal(exit_status=1, error="bad_intent", detail="no", echoed=True, round_trip_ms=1)
    check = LiumdVerifyCheck(lambda _ctx, _budget: _StubClient([refusal]), mode="enforce")

    result = await check.run(ctx)

    assert result.passed is False


async def _verifyx_runs(monkeypatch, outcomes, *, left_a_pull: bool) -> list[str]:
    """The reason code of each enforced VerifyX run on one node; an outcome is an answer or None, a pull not ended."""
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_VERIFYX", "enforce")
    step = VerifyXStep(seed=1, cipher_text="c")
    monkeypatch.setattr(LiumdVerifyCheck, "_prepare_verifyx", lambda *_: (step, object()))
    monkeypatch.setattr(LiumdVerifyCheck, "_consume_verifyx", lambda *_: object())
    ctx = _context(redis=FakeRedis())
    if left_a_pull:
        await ctx.services.redis.set(kept_pull_key(ctx.miner_hotkey, ctx.executor.uuid), "1")
    codes = []
    for answered in outcomes:
        run = (lambda _, intent: _ready(_answer(intent, {}))) if answered else _pull_not_ended
        result = await LiumdVerifyCheck(lambda *_, run=run: SimpleNamespace(run=run), mode="enforce").run(ctx)
        codes.append(result.event.reason_code)
        assert result.passed is (codes[-1] != "LOCAL_VERIFY_FAILED")
    return codes


async def _pull_not_ended(*_):
    raise LiumdUnavailable("pull_not_ended", "")


@pytest.mark.asyncio
async def test_enforce_leaves_a_run_that_measured_nothing_to_the_ssh_checks(monkeypatch):
    """DAH-8833: a deleted pod's pull outlasted the wait before the run, which is not the node's fault."""
    codes = await _verifyx_runs(monkeypatch, [None, True, None, None], left_a_pull=True)

    assert codes == ["LOCAL_VERIFY_FALLBACK", "LOCAL_VERIFY_OK", "LOCAL_VERIFY_FALLBACK", "LOCAL_VERIFY_FALLBACK"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("left_a_pull", "fallbacks"), [(True, 2), (False, 0)])
async def test_enforce_limits_the_runs_that_measured_nothing(monkeypatch, left_a_pull, fallbacks):
    codes = await _verifyx_runs(monkeypatch, [None] * 5, left_a_pull=left_a_pull)

    assert codes == ["LOCAL_VERIFY_FALLBACK"] * fallbacks + ["LOCAL_VERIFY_FAILED"] * (5 - fallbacks)


@pytest.mark.asyncio
async def test_enforce_fails_closed_on_a_chain_problem(monkeypatch):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_MATMUL", "enforce")
    monkeypatch.setattr(liumd, "chain_problem", lambda **_: "bad_chain")
    ctx = _context(validation=_matmul_validation())
    check = LiumdVerifyCheck(
        lambda _ctx, _budget: _StubClient(
            [lambda intent: _answer(intent, {"matmul": _step()})]
        ),
        mode="enforce",
    )

    result = await check.run(ctx)

    assert result.passed is False


@pytest.mark.asyncio
async def test_enforce_fails_closed_on_a_missing_step(monkeypatch):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_MATMUL", "enforce")
    ctx = _context(validation=_matmul_validation())
    check = LiumdVerifyCheck(
        lambda _ctx, _budget: _StubClient([lambda intent: _answer(intent, {})]),
        mode="enforce",
    )

    result = await check.run(ctx)

    assert result.passed is False


@pytest.mark.asyncio
async def test_shadow_never_fails(monkeypatch):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_MATMUL", "shadow")
    monkeypatch.setattr(LiumdVerifyCheck, "_due", lambda self, ctx: _ready("matmul"))
    monkeypatch.setattr(liumd, "renter_pod_created_since_cycle_start", _no_renter)
    ctx = _context(validation=_matmul_validation())
    refusal = LiumdRefusal(exit_status=1, error="bad_intent", detail="no", echoed=True, round_trip_ms=1)
    check = LiumdVerifyCheck(lambda _ctx, _budget: _StubClient([refusal]), mode="shadow")

    result = await check.run(ctx)

    assert result.passed is True


@pytest.mark.asyncio
async def test_shadow_skips_the_sample_when_a_renter_pod_started(monkeypatch):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_MATMUL", "shadow")
    monkeypatch.setattr(LiumdVerifyCheck, "_due", lambda self, ctx: _ready("matmul"))
    monkeypatch.setattr(liumd, "renter_pod_created_since_cycle_start", _renter_pod)
    ctx = _context(validation=_matmul_validation())
    client = _StubClient([lambda intent: _answer(intent, {"matmul": _step()})])
    check = LiumdVerifyCheck(lambda _ctx, _budget: client, mode="shadow")

    result = await check.run(ctx)

    assert result.passed is True
    assert client.intents == []


async def _ready(step: str) -> str:
    return step


async def _no_renter(ctx) -> None:
    return None


async def _renter_pod(ctx) -> str:
    return "pod_123"


@pytest.mark.asyncio
async def test_the_shadow_cadence_holds(monkeypatch):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_MATMUL", "shadow")
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_VERIFYX", "shadow")

    class _Redis:
        def __init__(self):
            self.counter = 0

        async def incr(self, key, ex=None):
            self.counter += 1
            return self.counter

    ctx = _context(validation=_matmul_validation(), redis=_Redis())
    check = LiumdVerifyCheck(mode="shadow")

    seen = [await check._due(ctx) for _ in range(8)]

    assert seen[:3] == [None, None, None]
    assert seen[3] == "matmul"
    assert seen[4:7] == [None, None, None]
    assert seen[7] == "verifyx"


@pytest.mark.asyncio
async def test_enforce_times_the_cards_call_on_the_validator(monkeypatch):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_MATMUL", "enforce")
    validation = _matmul_validation(_two_cards())
    ctx = _context(validation=validation)
    client = _StubClient([_cards_answer, _primary_answer])
    check = LiumdVerifyCheck(lambda _ctx, _budget: client, mode="enforce")

    result = await check.run(ctx)

    assert result.passed is True, result.event
    intents = client.intents
    assert intents[0]["steps"]["matmul"]["primary"] is False
    assert intents[0]["steps"]["verifyx"] is None
    assert intents[1]["steps"]["matmul"]["primary"] is True
    assert "devices" not in intents[1]["steps"]["matmul"]
    measured = validation.judge_all_cards.call_args.args[2]
    assert measured != 0.001  # the executor's timing is not what judged the cards


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_call", [1, 2])
async def test_a_chain_problem_on_either_split_call_fails_enforce(monkeypatch, bad_call):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_MATMUL", "enforce")
    calls = {"n": 0}

    def chain_problem(**_):
        calls["n"] += 1
        return "bad_chain" if calls["n"] == bad_call else None

    monkeypatch.setattr(liumd, "chain_problem", chain_problem)
    ctx = _context(validation=_matmul_validation(_two_cards()))
    client = _StubClient([_cards_answer, _primary_answer])
    check = LiumdVerifyCheck(lambda _ctx, _budget: client, mode="enforce")

    result = await check.run(ctx)

    assert result.passed is False
    assert len(client.intents) == bad_call


@pytest.mark.asyncio
async def test_shadow_sends_the_same_two_calls_as_enforce(monkeypatch):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_MATMUL", "shadow")
    monkeypatch.setattr(LiumdVerifyCheck, "_due", lambda self, ctx: _ready("matmul"))
    monkeypatch.setattr(liumd, "renter_pod_created_since_cycle_start", _no_renter)
    validation = _matmul_validation(_two_cards())
    ctx = _context(validation=validation)
    client = _StubClient([_cards_answer, _primary_answer])
    check = LiumdVerifyCheck(lambda _ctx, _budget: client, mode="shadow")

    result = await check.run(ctx)

    assert result.passed is True
    assert len(client.intents) == 2
    assert client.intents[0]["steps"]["matmul"]["primary"] is False
    assert client.intents[1]["steps"]["matmul"]["primary"] is True
    measured = validation.judge_all_cards.call_args.args[2]
    assert measured != 0.001


@pytest.mark.asyncio
async def test_the_shadow_line_counts_both_calls(monkeypatch):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_MATMUL", "shadow")
    monkeypatch.setattr(LiumdVerifyCheck, "_due", lambda self, ctx: _ready("matmul"))
    monkeypatch.setattr(liumd, "renter_pod_created_since_cycle_start", _no_renter)
    ctx = _context(validation=_matmul_validation(_two_cards()))

    def cards_answer(intent):
        answer = _cards_answer(intent)
        answer.deadline_hit = True
        return answer

    client = _StubClient([cards_answer, _primary_answer])
    check = LiumdVerifyCheck(lambda _ctx, _budget: client, mode="shadow")
    shadow = []
    check._metric = lambda *args, **fields: shadow.append(fields) if args[1] == "shadow" else None

    result = await check.run(ctx)

    assert result.passed is True
    assert shadow[0]["round_trip_ms"] == 12
    assert shadow[0]["executor_elapsed_ms"] == 10
    assert shadow[0]["deadline_hit"] is True


@pytest.mark.asyncio
async def test_shadow_logs_a_chain_problem_without_failing(monkeypatch):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_MATMUL", "shadow")
    monkeypatch.setattr(LiumdVerifyCheck, "_due", lambda self, ctx: _ready("matmul"))
    monkeypatch.setattr(liumd, "renter_pod_created_since_cycle_start", _no_renter)
    monkeypatch.setattr(liumd, "chain_problem", lambda **_: "bad_chain")
    ctx = _context(validation=_matmul_validation())
    check = LiumdVerifyCheck(
        lambda _ctx, _budget: _StubClient(
            [lambda intent: _answer(intent, {"matmul": _step()})]
        ),
        mode="shadow",
    )
    metrics = []
    check._metric = lambda *a, **k: metrics.append(a)

    result = await check.run(ctx)

    assert result.passed is True
    assert any(m[1:] == ("fallback", "chain", "bad_chain") for m in metrics)


async def _no_skip(ctx) -> None:
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize("enforced", [False, True])
async def test_an_unbuildable_cards_plan_fails_only_under_allcards_enforcement(monkeypatch, enforced):
    # the SSH path's rule: an unprobeable claim is a shadow verdict until all-cards enforcement is on
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_MATMUL", "enforce")
    monkeypatch.setattr(settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", enforced)
    monkeypatch.setattr(liumd, "_allcards_skip_reason", _no_skip, raising=False)
    ctx = _context(validation=_matmul_validation(_not_probed("no work-proof size for GPU model 'X'")))
    client = _StubClient([_primary_answer])
    check = LiumdVerifyCheck(lambda _ctx, _budget: client, mode="enforce")

    result = await check.run(ctx)

    assert result.passed is (not enforced), result.event
    if not enforced:
        assert len(client.intents) == 1
        assert "devices" not in client.intents[0]["steps"]["matmul"]


@pytest.mark.asyncio
async def test_a_skip_reason_sends_the_primary_card_only(monkeypatch):
    # rented_at_snapshot / standing_probe_failure skip the all-cards run here as on the SSH path
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_MATMUL", "enforce")

    async def rented(ctx):
        return "rented_at_snapshot"

    monkeypatch.setattr(liumd, "_allcards_skip_reason", rented, raising=False)
    validation = _matmul_validation(_two_cards())
    ctx = _context(validation=validation)
    client = _StubClient([_primary_answer])
    check = LiumdVerifyCheck(lambda _ctx, _budget: client, mode="enforce")

    result = await check.run(ctx)

    assert result.passed is True, result.event
    assert len(client.intents) == 1
    assert "devices" not in client.intents[0]["steps"]["matmul"]
    validation.prepare_all_cards.assert_not_called()


def _cards_timeout(intent):
    raise LiumdUnavailable("timeout", "no exit status within 300s")


def _cards_no_evidence(intent) -> LiumdAnswer:
    return _answer(intent, {"matmul": _step(status="failed", stdout="", data={})})


@pytest.mark.asyncio
@pytest.mark.parametrize("enforced", [False, True])
@pytest.mark.parametrize(
    "cards_call, reason",
    [(_cards_timeout, "timeout"), (_cards_no_evidence, "matmul_cards_failed")],
    ids=["cards_timeout", "cards_no_evidence"],
)
async def test_a_cards_call_miss_fails_the_node_only_under_allcards_enforcement(
    monkeypatch, cards_call, reason, enforced
):
    # the SSH path's rule: off, the all-cards outcome is only logged and the primary card decides
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_MATMUL", "enforce")
    monkeypatch.setattr(settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", enforced)
    monkeypatch.setattr(liumd, "_allcards_skip_reason", _no_skip, raising=False)
    client = _StubClient([cards_call, _primary_answer])
    check = LiumdVerifyCheck(lambda _ctx, _budget: client, mode="enforce")

    result = await check.run(_context(validation=_matmul_validation(_two_cards())))

    assert result.passed is (not enforced), result.event
    if enforced:
        assert result.event.what_we_saw["reason"] == reason
    else:
        assert len(client.intents) == 2
        assert "devices" not in client.intents[1]["steps"]["matmul"]


@pytest.mark.asyncio
@pytest.mark.parametrize("enforced", [False, True])
async def test_time_for_the_primary_but_not_the_cards_fails_only_under_allcards_enforcement(
    monkeypatch, enforced
):
    # 100s of budget: above the primary's 60s floor, below the 120s floor with the cards
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_MATMUL", "enforce")
    monkeypatch.setattr(settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", enforced)
    monkeypatch.setattr(liumd, "_allcards_skip_reason", _no_skip, raising=False)
    monkeypatch.setattr(liumd, "task_seconds_left", lambda ctx: 130)
    client = _StubClient([_primary_answer])
    check = LiumdVerifyCheck(lambda _ctx, _budget: client, mode="enforce")

    result = await check.run(_context(validation=_matmul_validation(_two_cards())))

    assert result.passed is (not enforced), result.event
    if enforced:
        assert result.event.what_we_saw["reason"] == "no_task_time"
        assert client.intents == []
    else:
        assert len(client.intents) == 1
        assert "devices" not in client.intents[0]["steps"]["matmul"]
