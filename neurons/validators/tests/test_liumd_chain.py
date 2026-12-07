from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest
from services.liumd_chain import (
    CHAIN_VERSION,
    _gcm_nonce,
    _key,
    _seal,
    canonical,
    chain_problem,
)
from services.task.checks.liumd_verify import LiumdVerifyCheck

NONCE = "n-123"


def _sealed_answer():
    specs = {"gpu": {"count": 1, "details": [{"gpu.uuid": "GPU-a", "gpu.capacity": 23034.0}]}}
    steps = {
        "matmul": {
            "status": "ok",
            "ms": 12,
            "exit_status": 0,
            "stdout": "answer",
            "stderr_tail": None,
            "stdout_sha256": hashlib.sha256(b"answer").hexdigest(),
            "error": None,
            "data": None,
        },
        "verifyx": {
            "status": "ok",
            "ms": 34,
            "exit_status": 0,
            "stdout": "vx",
            "stderr_tail": None,
            "stdout_sha256": hashlib.sha256(b"vx").hexdigest(),
            "error": None,
            "data": {"lib_sha256": "a" * 64},
        },
    }
    p0 = canonical(specs)
    k0 = _key("lium-chain/1/0", (NONCE.encode(), p0))
    c0 = _seal(k0, _gcm_nonce("c0", NONCE), p0)
    p1 = canonical(steps["matmul"])
    k1 = _key("lium-chain/1/1", (NONCE.encode(), k0, c0.encode(), p1))
    c1 = _seal(k1, _gcm_nonce("c1", NONCE), p1)
    p2 = canonical(steps["verifyx"])
    k2 = _key("lium-chain/1/2", (NONCE.encode(), k1, c1.encode(), p2))
    c2 = _seal(k2, _gcm_nonce("c2", NONCE), p2)
    return {
        "nonce": NONCE,
        "specs": specs,
        "steps": steps,
        "chain": {"version": CHAIN_VERSION, "c0": c0, "c1": c1, "c2": c2},
    }


def test_chain_opens_when_nothing_changed():
    answer = _sealed_answer()
    assert (
        chain_problem(
            nonce=answer["nonce"],
            specs=answer["specs"],
            raw_steps=answer["steps"],
            chain=answer["chain"],
        )
        is None
    )


@pytest.mark.parametrize("field", ["specs", "matmul", "verifyx"])
def test_chain_fails_when_a_link_is_altered(field):
    answer = _sealed_answer()
    if field == "specs":
        answer["specs"]["gpu"]["count"] = 2
        reason = "c0_invalid"
    elif field == "matmul":
        answer["steps"]["matmul"]["stdout"] = "changed"
        reason = "c1_invalid"
    else:
        answer["steps"]["verifyx"]["stdout"] = "changed"
        reason = "c2_invalid"
    # The library does not name the broken link: any failed tag is `chain_tag`.
    allowed = {reason, "chain_tag"}
    assert (
        chain_problem(
            nonce=answer["nonce"],
            specs=answer["specs"],
            raw_steps=answer["steps"],
            chain=answer["chain"],
        )
        in allowed
    )


def test_chain_rejects_missing_or_wrong_version():
    answer = _sealed_answer()
    assert (
        chain_problem(
            nonce=answer["nonce"],
            specs=answer["specs"],
            raw_steps=answer["steps"],
            chain=None,
        )
        == "chain_missing"
    )
    answer["chain"]["version"] = "lium-chain/2"
    assert (
        chain_problem(
            nonce=answer["nonce"],
            specs=answer["specs"],
            raw_steps=answer["steps"],
            chain=answer["chain"],
        )
        == "chain_version"
    )


class FakeRedis:
    def __init__(self):
        self.count = 0

    async def incr(self, key, ex=None):
        self.count += 1
        return self.count


def _ctx():
    return SimpleNamespace(
        executor=SimpleNamespace(uuid="exec-1"),
        default_extra={},
        services=SimpleNamespace(redis=FakeRedis()),
    )


@pytest.mark.asyncio
async def test_shadow_cadence_every_n_cycles(monkeypatch):
    from core import config

    monkeypatch.setattr(config.settings, "VALIDATOR_LIUMD_MATMUL", "shadow")
    monkeypatch.setattr(config.settings, "VALIDATOR_LIUMD_VERIFYX", "shadow")
    monkeypatch.setattr(config.settings, "LIUMD_SHADOW_EVERY_N_CYCLES", 4)
    check = LiumdVerifyCheck(mode="shadow")
    ctx = _ctx()
    got = [await check._due(ctx) for _ in range(8)]
    assert got == [None, None, None, "matmul", None, None, None, "verifyx"]


@pytest.mark.asyncio
async def test_shadow_cadence_alternates_one_step_per_cycle(monkeypatch):
    from core import config

    monkeypatch.setattr(config.settings, "VALIDATOR_LIUMD_MATMUL", "shadow")
    monkeypatch.setattr(config.settings, "VALIDATOR_LIUMD_VERIFYX", "shadow")
    monkeypatch.setattr(config.settings, "LIUMD_SHADOW_EVERY_N_CYCLES", 1)
    check = LiumdVerifyCheck(mode="shadow")
    ctx = _ctx()
    got = [await check._due(ctx) for _ in range(4)]
    assert got == ["matmul", "verifyx", "matmul", "verifyx"]


@pytest.mark.asyncio
async def test_shadow_cadence_single_step_runs_only_that_step(monkeypatch):
    from core import config

    monkeypatch.setattr(config.settings, "VALIDATOR_LIUMD_MATMUL", "shadow")
    monkeypatch.setattr(config.settings, "VALIDATOR_LIUMD_VERIFYX", "off")
    monkeypatch.setattr(config.settings, "LIUMD_SHADOW_EVERY_N_CYCLES", 1)
    check = LiumdVerifyCheck(mode="shadow")
    ctx = _ctx()
    assert [await check._due(ctx) for _ in range(3)] == ["matmul", "matmul", "matmul"]


def test_hard_caps_leave_room_in_a_fifteen_minute_cycle(monkeypatch):
    from core import config

    monkeypatch.setattr(config.settings, "LIUMD_ENFORCE_MATMUL_TIMEOUT_SECONDS", 120)
    monkeypatch.setattr(config.settings, "LIUMD_ENFORCE_VERIFYX_TIMEOUT_SECONDS", 240)
    monkeypatch.setattr(config.settings, "LIUMD_SHADOW_MATMUL_TIMEOUT_SECONDS", 90)
    monkeypatch.setattr(config.settings, "LIUMD_SHADOW_VERIFYX_TIMEOUT_SECONDS", 240)
    enforce = LiumdVerifyCheck(mode="enforce")
    assert enforce._cap_seconds(True, True) == 360
    assert enforce._cap_seconds(True, False) == 120
    assert enforce._cap_seconds(False, True) == 240
    shadow = LiumdVerifyCheck(mode="shadow")
    assert shadow._cap_seconds(True, False) == 90
    assert shadow._cap_seconds(False, True) == 240


def test_mode_flags_select_their_own_steps(monkeypatch):
    from core import config

    monkeypatch.setattr(config.settings, "VALIDATOR_LIUMD_MATMUL", "enforce")
    monkeypatch.setattr(config.settings, "VALIDATOR_LIUMD_VERIFYX", "shadow")
    assert LiumdVerifyCheck(mode="enforce")._selected() == (True, False)
    assert LiumdVerifyCheck(mode="shadow")._selected() == (False, True)
    assert LiumdVerifyCheck._shadow_steps() == ["verifyx"]

    monkeypatch.setattr(config.settings, "VALIDATOR_LIUMD_MATMUL", "off")
    monkeypatch.setattr(config.settings, "VALIDATOR_LIUMD_VERIFYX", "off")
    assert LiumdVerifyCheck(mode="enforce")._selected() == (False, False)
    assert LiumdVerifyCheck._shadow_steps() == []
