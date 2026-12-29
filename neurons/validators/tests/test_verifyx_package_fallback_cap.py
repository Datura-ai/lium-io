import logging
from types import SimpleNamespace

import pytest
from neurons.validators.src.services.task.checks import verifyx
from neurons.validators.src.services.task.checks.liumd_verify import LiumdVerifyCheck
from neurons.validators.src.services.task.checks.verifyx import MAX_PACKAGE_FALLBACK_PROBES, VerifyXCheck

from tests.helpers import build_context_config, build_services, build_state
from tests.test_verifyx_capacity_probe import (
    HOST_CAPACITY_MBPS,
    HOST_UPLOAD_MBPS,
    _cloudflare_unreachable_payload,
    _judge,
    _probe_payload,
    _run_check,
)
from tests.test_verifyx_check import DummyVerifyXService


async def _download_emas(context_factory, payloads: list[dict]) -> list[float]:
    emas = [HOST_CAPACITY_MBPS]
    for payload in payloads:
        result = await _run_check(
            context_factory, _judge(payload), prev_ema=emas[-1], prev_upload=HOST_UPLOAD_MBPS
        )
        emas.append(result.updates["state"].specs["network"]["ema_verifyx_download_speed"])
    return emas[1:]


def _streak_logs(caplog) -> int:
    return sum(
        "VERIFYX_PACKAGE_FALLBACK_STREAK" in record.getMessage() for record in caplog.records
    )


@pytest.mark.asyncio
async def test_past_the_cap_the_streak_is_logged_and_the_missing_capacity_reading_is_fed_as_zero(
    context_factory, caplog
):
    blocked = [_cloudflare_unreachable_payload()] * (MAX_PACKAGE_FALLBACK_PROBES + 1)

    with caplog.at_level(logging.WARNING, logger=verifyx.logger.name):
        emas = await _download_emas(context_factory, blocked)

    assert _streak_logs(caplog) == 1
    assert emas[-1] == pytest.approx(emas[-2] / 2)


@pytest.mark.asyncio
async def test_a_measured_probe_starts_the_count_again(context_factory, caplog):
    blocked = [_cloudflare_unreachable_payload()] * MAX_PACKAGE_FALLBACK_PROBES

    with caplog.at_level(logging.WARNING, logger=verifyx.logger.name):
        await _download_emas(context_factory, blocked + [_probe_payload()] + blocked)

    assert _streak_logs(caplog) == 0


def _slow_payload(partial: float, package: float) -> dict:
    payload = _cloudflare_unreachable_payload(package)
    payload["speedtest"]["partial_download_mbps"] = partial
    return payload


@pytest.mark.asyncio
async def test_past_the_cap_the_partial_reading_is_fed(context_factory):
    emas = await _download_emas(
        context_factory, [_slow_payload(70.0, 900.0)] * (MAX_PACKAGE_FALLBACK_PROBES + 1)
    )

    assert emas[-1] == pytest.approx((emas[-2] + 70.0) / 2)


async def _overrides_after(context_factory, payloads: list[dict]) -> list[dict | None]:
    """The challenge overrides the next SSH run and the next liumd run send after these probes."""
    await _download_emas(context_factory, payloads)
    verifyx_service = DummyVerifyXService(success=True, updated_specs=_judge(_probe_payload()))
    sent = []

    def prepare(specs, extra, overrides=None):
        sent.append(overrides)
        return SimpleNamespace(seed=1, cipher_text="cipher")

    verifyx_service.prepare_verifyx_challenge = prepare
    ctx = context_factory(
        services=build_services(verifyx=verifyx_service),
        config=build_context_config(),
        state=build_state(specs={"gpu": {"count": 8}, "network": {}}),
        miner_hotkey="miner-hotkey",
    )
    LiumdVerifyCheck._prepare_verifyx(SimpleNamespace(), ctx, ctx.state.specs)
    await VerifyXCheck().run(ctx)
    return [verifyx_service.called_with["challenge_config_overrides"], *sent]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payloads, full",
    [
        ([_slow_payload(70.0, 900.0)] * (MAX_PACKAGE_FALLBACK_PROBES - 1), False),
        ([_slow_payload(70.0, 900.0)] * MAX_PACKAGE_FALLBACK_PROBES, True),
        ([_slow_payload(70.0, 900.0)] * MAX_PACKAGE_FALLBACK_PROBES + [_slow_payload(900.0, 70.0)], True),
        ([_slow_payload(70.0, 900.0)] * MAX_PACKAGE_FALLBACK_PROBES + [_probe_payload()], False),
    ],
    ids=["below-the-cap", "at-the-cap", "a-partial-reading-keeps-the-count", "a-full-reading-starts-it-again"],
)
async def test_at_the_cap_the_next_run_waits_for_a_full_reading(context_factory, payloads, full):
    expected = {"network_floor_mbps": 50.0} if full else None

    assert await _overrides_after(context_factory, payloads) == [expected, expected]
