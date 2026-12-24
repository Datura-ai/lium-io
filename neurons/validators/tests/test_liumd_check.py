"""Behaviour of the liumd check: enforce is fail-closed, shadow never fails, and the cadence holds."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import services.task.checks.liumd_verify as liumd
from core.config import settings
from services.liumd_exec_client import LiumdRefusal
from services.matrix_validation_service import AllCardsPlan
from services.task.checks.liumd_verify import LiumdVerifyCheck

from tests.helpers import (
    build_context_config,
    build_services,
    build_state,
    make_context,
)

SPECS = {"gpu": {"count": 1, "details": [{"uuid": "GPU-1", "name": "H100", "capacity": 81559}]}}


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
