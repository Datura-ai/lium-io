"""The early liumd facts read, and the binary refresh that precedes it."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from helpers import build_context_config, build_services, make_context

from services.liumd_binary_refresh import LiumdRefresh
from services.executor_api_client import LiumdAnswer, LiumdUnavailable
from services.liumd_exec_client import LiumdCollectSnapshot, LiumdRefusal
from services.task import liumd_facts

from core.config import settings


def _answer() -> LiumdAnswer:
    return LiumdAnswer(
        nonce="nonce",
        executor_uuid="executor-123",
        executor_version="liumd/0.1.0",
        elapsed_ms=10,
        deadline_hit=False,
        steps={},
        round_trip_ms=20,
        specs={"gpu": {"count": 0, "details": []}},
    )


def _ctx(*, keypair=True):
    return make_context(
        config=build_context_config(validator_keypair=object() if keypair else None),
        services=build_services(),
    )


class _Client:
    def __init__(self, answer, intents):
        self.answer = answer
        self.intents = intents

    async def run(self, _ssh, intent):
        self.intents.append(intent)
        return self.answer


def test_no_keypair_starts_no_read():
    assert liumd_facts.start_liumd_facts(_ctx(keypair=False)) is None


def test_a_start_failure_returns_none_instead_of_raising(monkeypatch):
    def no_loop(coro):
        coro.close()
        raise RuntimeError("no running event loop")

    monkeypatch.setattr(liumd_facts.asyncio, "create_task", no_loop)

    assert (
        liumd_facts.start_liumd_facts(_ctx(), lambda _ctx, _budget: _Client(_answer(), [])) is None
    )


@pytest.mark.asyncio
async def test_the_read_asks_for_facts_only_and_returns_the_answer():
    intents: list[dict] = []
    answer = _answer()

    task = liumd_facts.start_liumd_facts(_ctx(), lambda _ctx, _budget: _Client(answer, intents))

    assert task is not None
    assert await task is answer
    assert len(intents) == 1
    assert intents[0]["steps"]["inspector"] is False
    assert not intents[0]["steps"]["matmul"]
    assert not intents[0]["steps"]["verifyx"]


@pytest.mark.asyncio
async def test_a_failed_binary_refresh_is_unavailable_not_the_stale_answer(monkeypatch):
    monkeypatch.setattr(settings, "LIUMD_BINARY_REFRESH_ENABLED", True)
    monkeypatch.setattr(
        liumd_facts,
        "refresh_liumd_from_answer",
        AsyncMock(return_value=LiumdRefresh(False, "old-build", "curl exit None")),
    )
    intents: list[dict] = []

    answer = await liumd_facts._facts_only(
        _ctx(), lambda _ctx, _budget: _Client(_answer(), intents)
    )

    assert isinstance(answer, LiumdUnavailable)
    assert answer.reason == "binary_refresh_failed"
    assert answer.detail == "curl exit None"
    assert len(intents) == 1


@pytest.mark.asyncio
async def test_a_skipped_refresh_keeps_the_stale_answer(monkeypatch):
    monkeypatch.setattr(settings, "LIUMD_BINARY_REFRESH_ENABLED", True)
    monkeypatch.setattr(
        liumd_facts,
        "refresh_liumd_from_answer",
        AsyncMock(return_value=LiumdRefresh(False, "old-build", "download failed", skipped=True)),
    )
    intents: list[dict] = []
    stale = _answer()

    answer = await liumd_facts._facts_only(_ctx(), lambda _ctx, _budget: _Client(stale, intents))

    assert answer is stale
    assert len(intents) == 1


@pytest.mark.asyncio
async def test_a_changed_binary_reruns_the_read(monkeypatch):
    monkeypatch.setattr(settings, "LIUMD_BINARY_REFRESH_ENABLED", True)
    monkeypatch.setattr(
        liumd_facts,
        "refresh_liumd_from_answer",
        AsyncMock(return_value=LiumdRefresh(True, "new-build", changed=True)),
    )
    intents: list[dict] = []

    answer = await liumd_facts._facts_only(
        _ctx(), lambda _ctx, _budget: _Client(_answer(), intents)
    )

    assert isinstance(answer, LiumdAnswer)
    assert len(intents) == 2


class _CollectClient:
    def __init__(self, answer, intents):
        self.answer = answer
        self.intents = intents

    async def collect_rentals(self, _ssh, intent):
        self.intents.append(intent)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _rentals_answer() -> LiumdCollectSnapshot:
    return LiumdCollectSnapshot(
        nonce="nonce",
        executor_uuid="executor-123",
        collected_at=1_800_000_000,
        elapsed_ms=10,
        snapshot={"containers": [], "self_container_id": None},
        build_sha="abc1234",
        round_trip_ms=20,
    )


@pytest.mark.asyncio
async def test_the_rentals_snapshot_starts_only_for_its_flags(monkeypatch):
    monkeypatch.setattr(settings, "LIUMD_RENTALS_SHADOW_ENABLED", False)
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_RENTALS", False)
    assert liumd_facts.start_liumd_rentals_snapshot(_ctx()) is None
    for shadow, cutover in ((True, False), (False, True)):
        monkeypatch.setattr(settings, "LIUMD_RENTALS_SHADOW_ENABLED", shadow)
        monkeypatch.setattr(settings, "VALIDATOR_LIUMD_RENTALS", cutover)
        task = liumd_facts.start_liumd_rentals_snapshot(
            _ctx(), lambda _ctx, _budget: _CollectClient(_rentals_answer(), [])
        )
        assert task is not None
        assert await task is not None


def test_no_keypair_starts_no_rentals_read(monkeypatch):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_RENTALS", True)
    assert liumd_facts.start_liumd_rentals_snapshot(_ctx(keypair=False)) is None


@pytest.mark.asyncio
async def test_the_rentals_read_asks_for_its_domain_and_stores_the_envelope(monkeypatch):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_RENTALS", True)
    intents: list[dict] = []

    task = liumd_facts.start_liumd_rentals_snapshot(
        _ctx(), lambda _ctx, _budget: _CollectClient(_rentals_answer(), intents)
    )

    assert task is not None
    envelope = await task
    assert envelope["snapshot"] == {"containers": [], "self_container_id": None}
    assert envelope["nonce"] == "nonce"
    assert envelope["build_sha"] == "abc1234"
    assert envelope["round_trip_ms"] == 20
    assert len(intents) == 1
    assert intents[0]["domain"] == "rentals"


@pytest.mark.asyncio
async def test_a_failed_or_refused_rentals_read_is_none(monkeypatch):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_RENTALS", True)
    for answer in (
        LiumdUnavailable("timeout", "no exit status"),
        LiumdRefusal(exit_status=5, error="busy", detail="busy", echoed=True, round_trip_ms=3),
    ):
        task = liumd_facts.start_liumd_rentals_snapshot(
            _ctx(), lambda _ctx, _budget, answer=answer: _CollectClient(answer, [])
        )
        assert task is not None
        assert await task is None


class _SecurityClient:
    def __init__(self, answer, intents):
        self.answer = answer
        self.intents = intents

    async def collect_security(self, _ssh, intent):
        self.intents.append(intent)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _security_answer() -> LiumdCollectSnapshot:
    return LiumdCollectSnapshot(
        nonce="nonce",
        executor_uuid="executor-123",
        collected_at=1_800_000_000,
        elapsed_ms=10,
        snapshot={"dmi": {"product_uuid": "uuid-1"}, "errors": []},
        build_sha="abc1234",
        round_trip_ms=20,
    )


@pytest.mark.asyncio
async def test_the_security_snapshot_starts_only_for_its_flags(monkeypatch):
    monkeypatch.setattr(settings, "LIUMD_SECURITY_SHADOW_ENABLED", False)
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_SECURITY", False)
    assert liumd_facts.start_liumd_security_snapshot(_ctx()) is None
    for shadow, cutover in ((True, False), (False, True)):
        monkeypatch.setattr(settings, "LIUMD_SECURITY_SHADOW_ENABLED", shadow)
        monkeypatch.setattr(settings, "VALIDATOR_LIUMD_SECURITY", cutover)
        task = liumd_facts.start_liumd_security_snapshot(
            _ctx(), lambda _ctx, _budget: _SecurityClient(_security_answer(), [])
        )
        assert task is not None
        assert await task is not None


def test_no_keypair_starts_no_security_read(monkeypatch):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_SECURITY", True)
    assert liumd_facts.start_liumd_security_snapshot(_ctx(keypair=False)) is None


@pytest.mark.asyncio
async def test_the_security_read_asks_for_its_domain_and_stores_the_envelope(monkeypatch):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_SECURITY", True)
    intents: list[dict] = []

    task = liumd_facts.start_liumd_security_snapshot(
        _ctx(), lambda _ctx, _budget: _SecurityClient(_security_answer(), intents)
    )

    assert task is not None
    envelope = await task
    assert envelope["snapshot"] == {"dmi": {"product_uuid": "uuid-1"}, "errors": []}
    assert envelope["nonce"] == "nonce"
    assert envelope["build_sha"] == "abc1234"
    assert envelope["round_trip_ms"] == 20
    assert len(intents) == 1
    assert intents[0]["domain"] == "security"


@pytest.mark.asyncio
async def test_a_failed_or_refused_security_read_is_none(monkeypatch):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_SECURITY", True)
    for answer in (
        LiumdUnavailable("timeout", "no exit status"),
        LiumdRefusal(exit_status=5, error="busy", detail="busy", echoed=True, round_trip_ms=3),
    ):
        task = liumd_facts.start_liumd_security_snapshot(
            _ctx(), lambda _ctx, _budget, answer=answer: _SecurityClient(answer, [])
        )
        assert task is not None
        assert await task is None


def test_the_stored_security_snapshot_is_the_envelope_document():
    from helpers import build_state

    assert liumd_facts.stored_security_snapshot(_ctx()) is None
    ctx = make_context(state=build_state(security_snapshot={"snapshot": {"dmi": {}}}))
    assert liumd_facts.stored_security_snapshot(ctx) == {"dmi": {}}
    ctx = make_context(state=build_state(security_snapshot={"snapshot": None}))
    assert liumd_facts.stored_security_snapshot(ctx) is None
