"""Spot-node pay and the secure floor.

Spot: an idle spot node running Lium fillers is paid min(0.9 x its GPU configuration's average
filler revenue per GPU-hour, 0.8 x the secure pay after the secure cap and the secure floor), outside the secure
buckets, diluted above the secure cap of its GPU model and bucket in a spot pool of its own
(DAH-5944), and a GPU model's spot nodes together at most 0.9 x what its fillers earn per hour (DAH-5128).
Secure floor: an idle secure node's cap-diluted rate is raised to 0.8 x that average, even
above its listed rate. The two factors are separate constants. No cap (owner rule): spot pay and floor top-ups are paid on top of the
burn-capped rental share, up to the whole incentive pool.
"""

import json
import logging
import math
from types import SimpleNamespace

import pytest
from core.config import settings
from core.settlement import cycle_node_shares
from core.validator import settle_cycle_results
from datura.requests.miner_requests import ExecutorSSHInfo
from incentive.config import DEFAULT_PRICE, IncentiveConfig
from incentive import rental_price
from incentive.miner_incentive_log import MinerLogLine, ZeroIncentiveReason
from incentive.policy import ScoringPolicy
from incentive.rental_models import ExecutorEstimateParams
from incentive.rental_price import RentalPriceIncentive
from incentive.utils import cycle_monitor, log_for_monitoring
from services.const import SECONDS_PER_BLOCK, TEMPO
from protocol.vc_protocol.compute_requests import FillerRevenueByGpuConfig, RentedExecutorsResponse
from services.task.result_handler import ResultHandler, rental_pay_flags
from services.task_service import JobResult

from tests.helpers import build_state, default_executor, scoring_rates

H100 = "NVIDIA H100 80GB HBM3"
HOURLY_RATE = 10.0
BUCKET_CAP = 8
# large enough that the rental share stays under the burn-emission cap, except where a test says so
TAO_PRICE = 1_000_000.0
# small enough that the rental share is capped at the burn emission
AT_CAP_TAO_PRICE = 1e-6
ALPHA_RATE = 1.0
MINER_POOL_RATIO = 0.5
# the owner's factors, written out rather than imported so that a change to either constant fails here
SPOT_FACTOR = 0.9
FLOOR_FACTOR = 0.8
SPOT_RENTAL_FACTOR = 0.5


def _config(cap: int = BUCKET_CAP) -> IncentiveConfig:
    return IncentiveConfig(
        rental_incentive_gpu_types=["H100"],
        max_unrented_gpus={"H100": {8: cap}},
        rental_prices_per_hour={H100: HOURLY_RATE},
        gpu_count_custom_prices={"*": {"*": DEFAULT_PRICE}},
    )


def _node(uuid: str, **overrides) -> JobResult:
    fields: dict = dict(
        executor_info=ExecutorSSHInfo(
            uuid=uuid,
            address="192.0.2.1",
            port=8080,
            ssh_username="root",
            ssh_port=22,
            python_path="/usr/bin/python3",
            root_dir="/tmp",
        ),
        score=1.0,
        job_score=1.0,
        job_batch_id="2026-09-28 00:00:00",
        log_status="success",
        log_text="ok",
        gpu_model=H100,
        gpu_count=8,
        collateral_deposited=True,
        sysbox_runtime=True,
        has_lium_filler=True,
    )
    fields.update(overrides)
    return JobResult(**fields)


# what the GPU model's fillers earn per hour, more than any test's spot nodes are paid together
AMPLE_FILLER_EARNINGS = 1_000_000.0


def _spot(uuid: str = "spot-1", **overrides) -> JobResult:
    return _node(
        uuid,
        **{
            "is_spot": True,
            "is_on_spot_pay_list": True,
            "has_lium_filler": True,
            "filler_revenue_usd_per_hour": AMPLE_FILLER_EARNINGS,
            **overrides,
        },
    )


def _run(
    results: list[JobResult],
    config: IncentiveConfig | None = None,
    tao_price: float = TAO_PRICE,
) -> RentalPriceIncentive:
    rates = scoring_rates(tao_price=tao_price, alpha_rate=ALPHA_RATE, miner_pool_ratio=MINER_POOL_RATIO)
    incentive = RentalPriceIncentive(
        config or _config(), rates, {"hk": results}, {}, policy=ScoringPolicy.current()
    )
    incentive.calculate_mining_scores(observe_portions=cycle_monitor())
    return incentive


def _without_filler_averages(results: list[JobResult]) -> list[JobResult]:
    # the same cycle with no spot pay and no floor top-up: neither is paid without an average
    for result in results:
        result.filler_revenue_per_gpu_hour = None
    return results


def _codes(result: JobResult) -> list[str]:
    return [reason.reason for reason in result.zero_incentive_reasons]


def _paid_rate(result: JobResult) -> float:
    # a floored node: its listed or diluted rate plus the top-up; a spot node: its spot rate
    if result.spot_pay_candidate:
        return result.effective_rate or 0.0
    return (result.effective_rate or 0.0) + (result.floor_top_up_rate or 0.0) + (result.flex_spot_half_rate or 0.0)


def _paid_cost(incentive: RentalPriceIncentive) -> float:
    return sum(r.gpu_count * _paid_rate(r) for r in incentive.job_results["hk"])


def _share_per_usd_hour(tao_price: float) -> float:
    return (TEMPO * SECONDS_PER_BLOCK) / 3600 / MINER_POOL_RATIO / (TEMPO * tao_price * ALPHA_RATE)


def _assert_pool_pays_exactly(incentive: RentalPriceIncentive) -> None:
    # the buckets pay from the rental share, spot pay and top-ups from the share on top of it
    assert incentive.total_rental_cost + incentive._unbucketed_rental_cost == pytest.approx(
        _paid_cost(incentive)
    )
    assert sum(r.incentive for r in incentive.job_results["hk"]) == pytest.approx(
        incentive.rental_share + incentive.unbucketed_share
    )


RENTAL_LINE = "Rental price incentive for executor is calculated successfully"
SPOT_LINE = "Spot-tier incentive for executor is calculated successfully"
FLOOR_APPLIED = "secure_filler_revenue_floor_applied"
FLOOR_NOT_PAID = "secure_filler_revenue_floor_not_paid"
FLEX_ABOVE_BUCKET_RATE = "flex_pay_above_bucket_rate_calculated"


def _logged(result: JobResult, marker: str) -> list[dict]:
    """The fields of every miner-facing line whose message starts with, or whose event is, `marker`."""
    lines: list[dict] = []
    for line in result.incentive_logs:
        message, _, fields = line.partition(" >>> ")
        parsed: dict = json.loads(fields)
        if message.startswith(marker) or parsed.get("event") == marker:
            lines.append(parsed)
    return lines


def _incentive_from_logged_formulas(result: JobResult) -> float:
    """The incentive a miner recomputes from the formula lines alone."""
    total: float = 0.0
    for f in _logged(result, RENTAL_LINE):
        total += f["rental_share"] * f["gpu_count"] * f["effective_rate"] / f["total_rental_cost"]
    for f in _logged(result, SPOT_LINE):
        total += f["unbucketed_share"] * f["gpu_count"] * f["effective_rate"] / f["unbucketed_rental_cost"]
    for f in _logged(result, FLOOR_APPLIED) + _logged(result, FLEX_ABOVE_BUCKET_RATE):
        unbucketed_rate = f["floor_top_up_rate"] + f.get("flex_spot_half_rate", 0.0)
        total += f["unbucketed_share"] * f["gpu_count"] * unbucketed_rate / f["unbucketed_rental_cost"]
    return total


def _half_clamp_tao_price(flex_nodes: int = 0) -> float:
    # for _over_cap_cycle(8.0) plus one spot node: the buckets alone stay under the burn cap, but
    # the extras would take the rental side past the pool by half their own share.
    # A FLEX node (_half_clamp_flex) takes a place in the bucket and half a secure node's pay from it.
    burn_emission = ScoringPolicy.current().total_burn_emission
    diluted_rate = HOURLY_RATE / (2 + flex_nodes)
    secure_pays = 2 + flex_nodes / 2
    bucket_cost = secure_pays * 8 * diluted_rate
    extra_cost = 8 * SPOT_FACTOR * 2.0 + secure_pays * 8 * (FLOOR_FACTOR * 8.0 - diluted_rate)
    extra_cost += flex_nodes * 8 * SPOT_FACTOR * 2.0 / 2
    return _share_per_usd_hour(1.0) * (bucket_cost + extra_cost / 2) / burn_emission


def _top_up_pay(incentive: RentalPriceIncentive, result: JobResult) -> float:
    if result.floor_top_up_rate is None:
        return 0.0
    return (
        incentive.unbucketed_share
        * result.gpu_count
        * result.floor_top_up_rate
        / incentive._unbucketed_rental_cost
    )


@pytest.fixture
def spot_rental_on(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_SPOT_RENTAL_INCENTIVE", True)


@pytest.fixture(autouse=True)
def spot_rental_incentive_off(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_SPOT_RENTAL_INCENTIVE", False)


# ── spot-node pay ────────────────────────────────────────────────────────────


def test_spot_is_paid_the_filler_side_when_it_is_lower():
    spot = _spot(filler_revenue_per_gpu_hour=2.0)
    secure = _node("secure-1")

    incentive = _run([spot, secure])

    assert spot.effective_rate == pytest.approx(SPOT_FACTOR * 2.0)
    assert spot.incentive > 0
    assert spot.incentive / secure.incentive == pytest.approx(SPOT_FACTOR * 2.0 / HOURLY_RATE)
    assert spot.incentive_formula_version == "rental_price_v2"
    assert spot.mining_score == 0
    assert _codes(spot) == []
    _assert_pool_pays_exactly(incentive)


def test_spot_is_paid_0p9x_default_job_earnings_and_the_secure_floor_0p8x():
    # DAH-6328: Spot gets 0.9x what Default Jobs earn; DAH-8593: the Secure floor is 0.8x
    assert rental_price.FILLER_REVENUE_PAY_FACTOR == pytest.approx(0.9)
    assert rental_price.SECURE_FILLER_REVENUE_FLOOR_FACTOR == pytest.approx(0.8)


def test_a_crowded_model_s_spot_nodes_together_get_0p9x_its_filler_earnings():
    earnings = 8 * 2.0
    spots = [_spot(f"spot-{i}", filler_revenue_per_gpu_hour=2.0, filler_revenue_usd_per_hour=earnings) for i in range(4)]

    _run(spots, _config(cap=4 * 8))

    assert sum(s.gpu_count * s.effective_rate for s in spots) == pytest.approx(0.9 * earnings)


def test_one_spot_node_keeps_its_rate_while_the_model_earns_more():
    spot = _spot(filler_revenue_per_gpu_hour=2.0, filler_revenue_usd_per_hour=8 * 2.0)

    incentive = _run([spot])

    assert spot.spot_pool_multiplier == pytest.approx(1.0)
    assert spot.effective_rate == pytest.approx(SPOT_FACTOR * 2.0)
    _assert_pool_pays_exactly(incentive)


def test_spot_nodes_of_a_model_share_what_its_fillers_earn(caplog):
    # Fish: n $/h of B300 filler earnings is split across all spot nodes, not paid per node
    earnings = 8 * 2.0
    spots = [_spot(f"spot-{i}", filler_revenue_per_gpu_hour=2.0, filler_revenue_usd_per_hour=earnings) for i in range(4)]
    secure = _node("secure-1")

    # a cap that fits all four spot nodes, so only the filler-earnings pool scales them
    incentive = _run([*spots, secure], _config(cap=4 * 8))

    assert sum(s.gpu_count * s.effective_rate for s in spots) == pytest.approx(SPOT_FACTOR * earnings)
    for spot in spots:
        assert spot.spot_pool_multiplier == pytest.approx(0.25)
        assert spot.effective_rate == pytest.approx(SPOT_FACTOR * 2.0 / 4)
    assert secure.effective_rate == pytest.approx(HOURLY_RATE)
    assert _logged(spots[0], SPOT_LINE)[0]["spot_pool_multiplier"] == pytest.approx(0.25)
    [model_line] = [r for r in caplog.records if r.getMessage().startswith("Spot pay shares the GPU model's filler earnings")]
    assert model_line.msg.extra["spot_pool_multiplier"] == pytest.approx(0.25)
    assert model_line.msg.extra["filler_revenue_usd_per_hour"] == pytest.approx(earnings)
    assert model_line.msg.extra["spot_gpu_count"] == 4 * 8
    _assert_pool_pays_exactly(incentive)


def test_a_model_s_spot_pool_does_not_dilute_another_model():
    a100 = "NVIDIA A100-SXM4-80GB"
    config = IncentiveConfig(
        rental_incentive_gpu_types=["H100", "A100"],
        max_unrented_gpus={"H100": {8: 2 * 8}, "A100": {8: BUCKET_CAP}},
        rental_prices_per_hour={H100: HOURLY_RATE, a100: HOURLY_RATE},
        gpu_count_custom_prices={"*": {"*": DEFAULT_PRICE}},
    )
    crowded = [_spot(f"h-{i}", filler_revenue_per_gpu_hour=2.0, filler_revenue_usd_per_hour=8.0) for i in range(2)]
    alone = _spot("a-1", gpu_model=a100, filler_revenue_per_gpu_hour=2.0)

    _run([*crowded, alone], config)

    assert crowded[0].spot_pool_multiplier == pytest.approx(8.0 / 32.0)
    assert alone.spot_pool_multiplier == pytest.approx(1.0)


def test_spot_without_measured_model_earnings_gets_zero():
    spot = _spot(filler_revenue_per_gpu_hour=2.0, filler_revenue_usd_per_hour=None)

    _run([spot])

    assert spot.effective_rate == 0
    assert spot.incentive == 0


def test_model_earnings_add_every_usable_configuration():
    rented = RentedExecutorsResponse(
        executors={},
        filler_revenue_by_gpu_config=[
            FillerRevenueByGpuConfig(base_model="B300", gpu_count=8, usd_per_gpu_hour=3.0, gpu_hours=480.0),
            FillerRevenueByGpuConfig(base_model="B300", gpu_count=1, usd_per_gpu_hour=2.0, gpu_hours=48.0),
            FillerRevenueByGpuConfig(base_model="B300", gpu_count=2, usd_per_gpu_hour=9.0, gpu_hours=1.0),
            FillerRevenueByGpuConfig(base_model="H100", gpu_count=8, usd_per_gpu_hour=1.0, gpu_hours=480.0),
        ],
    )

    # 3 x 480 / 24 + 2 x 48 / 24; the 1 GPU-hour sample is under the minimum
    assert rented.get_filler_revenue_usd_per_hour("B300", 24.0) == pytest.approx(60.0 + 4.0)
    assert rented.get_filler_revenue_usd_per_hour("B200", 24.0) is None


def test_spot_is_paid_the_secure_side_when_it_is_lower():
    spot = _spot(filler_revenue_per_gpu_hour=1.2 * HOURLY_RATE)
    secure = _node("secure-1")

    _run([spot, secure])

    assert spot.effective_rate == pytest.approx(rental_price.SPOT_IDLE_SECURE_RATE_SHARE * HOURLY_RATE)
    assert spot.incentive == pytest.approx(rental_price.SPOT_IDLE_SECURE_RATE_SHARE * secure.incentive)
    assert "secure_rate = 0.8 * secure_pay" in _messages(spot, SPOT_LINE)[0]
    assert "max(hourly_rate * the Secure cap multiplier of the GPU model and bucket, 0.8 * " in _messages(spot, SPOT_LINE)[0]


def test_spot_ceiling_follows_the_secure_rate_after_the_cap():
    # DAH-8593: two 8x secure nodes in an 8-GPU bucket are paid HOURLY_RATE / 2; spot gets at most 0.8 x that
    spot = _spot(filler_revenue_per_gpu_hour=6.0)
    secure_nodes = _over_cap_cycle(None)

    incentive = _run([spot, *secure_nodes])

    assert _paid_rate(secure_nodes[0]) == pytest.approx(HOURLY_RATE * 0.5)
    assert spot.effective_rate == pytest.approx(rental_price.SPOT_IDLE_SECURE_RATE_SHARE * HOURLY_RATE * 0.5)
    _assert_pool_pays_exactly(incentive)


def test_spot_ceiling_follows_the_secure_floor():
    # the floor lifts the diluted secure rate to 0.8 x 20; spot gets at most 0.8 x that, under its own 0.9 x 20
    spot = _spot(filler_revenue_per_gpu_hour=20.0, filler_revenue_per_gpu_hour_at_secure_sample=20.0)
    secure_nodes = _over_cap_cycle(20.0)

    incentive = _run([spot, *secure_nodes])

    assert _paid_rate(secure_nodes[0]) == pytest.approx(FLOOR_FACTOR * 20.0)
    assert spot.effective_rate == pytest.approx(rental_price.SPOT_IDLE_SECURE_RATE_SHARE * FLOOR_FACTOR * 20.0)
    assert spot.effective_rate < _paid_rate(secure_nodes[0])
    _assert_pool_pays_exactly(incentive)


def test_spot_ceiling_takes_no_floor_from_a_sample_too_thin_for_a_secure_node():
    # 2 to under 24 filler GPU-hours: a secure node gets no floor, so the spot ceiling has none either
    spot = _spot(filler_revenue_per_gpu_hour=20.0, filler_revenue_per_gpu_hour_at_secure_sample=None)
    secure_nodes = _over_cap_cycle(None)

    _run([spot, *secure_nodes])

    assert _paid_rate(secure_nodes[0]) == pytest.approx(HOURLY_RATE * 0.5)
    assert spot.effective_rate == pytest.approx(rental_price.SPOT_IDLE_SECURE_RATE_SHARE * HOURLY_RATE * 0.5)


def test_spot_secure_side_carries_the_nodes_own_sysbox_and_driver():
    spot = _spot(filler_revenue_per_gpu_hour=4 * HOURLY_RATE, sysbox_runtime=False)

    _run([spot])

    assert spot.sysbox_multiplier == 0
    assert spot.effective_rate == 0


def test_spot_secure_side_is_zero_below_the_minimum_driver():
    spot = _spot(filler_revenue_per_gpu_hour=2.0, nvidia_driver_version="535.104.05")

    _run([spot, _node("secure-1")])

    assert spot.driver_multiplier == 0
    assert spot.effective_rate == 0
    assert spot.incentive == 0
    assert _codes(spot) == [ZeroIncentiveReason.NVIDIA_DRIVER_BELOW_MINIMUM]


def test_spot_without_a_lium_filler_gets_zero():
    spot = _spot(has_lium_filler=False, filler_revenue_per_gpu_hour=2.0)

    _run([spot])

    assert spot.incentive == 0
    assert _codes(spot) == [ZeroIncentiveReason.SPOT_WITHOUT_LIUM_FILLER]


def test_spot_whose_config_has_no_average_gets_zero():
    spot = _spot(filler_revenue_per_gpu_hour=None)

    _run([spot])

    assert spot.incentive == 0
    assert _codes(spot) == [ZeroIncentiveReason.SPOT_NO_FILLER_REVENUE_FOR_GPU_CONFIG]


def test_spot_over_its_cap_is_diluted_and_does_not_dilute_secure_nodes():
    # DAH-5944: four 8x spot nodes in the 8-GPU cap of their own pool; one 8x secure node in its own
    spots = [_spot(f"spot-{i}", filler_revenue_per_gpu_hour=2.0) for i in range(4)]
    secure = _node("secure-1")

    incentive = _run([*spots, secure])

    assert secure.unrented_cap_multiplier == 1.0
    assert secure.effective_rate == HOURLY_RATE
    assert incentive.unrented_count_by_bucket[("H100", 8)] == 8
    assert incentive.spot_count_by_bucket[("H100", 8)] == 32
    for spot in spots:
        assert spot.spot_cap_multiplier == pytest.approx(8 / 32)
        # the secure tier fields stay unset, so no reader counts a spot node as a secure tier member
        assert (spot.max_cap, spot.total_unrented_by_gpu_type, spot.unrented_cap_multiplier) == (None, None, None)
        assert spot.effective_rate == pytest.approx(SPOT_FACTOR * 2.0 * 8 / 32)
    [line] = _logged(spots[0], SPOT_LINE)
    assert (line["spot_gpus_in_bucket"], line["spot_cap"], line["count_bucket"]) == (
        32,
        BUCKET_CAP,
        8,
    )
    assert line["spot_cap_multiplier"] == pytest.approx(0.25)
    assert any("Spot cap dilution applied: 32 idle Spot GPUs" in m for m in _messages(spots[0], SPOT_LINE))
    _assert_pool_pays_exactly(incentive)


@pytest.mark.parametrize("filler_revenue_per_gpu_hour", [12.0, None], ids=["measured", "unmeasured"])
def test_four_8x_spot_nodes_over_the_cap_are_paid_the_capped_total(filler_revenue_per_gpu_hour):
    # 4 x 8 GPUs at 0.8 x the 10 $/h Secure rate is 256 $/h uncapped; the 8-GPU cap pays 8 x 8 = 64 $/h
    spots = [_spot(f"spot-{i}", filler_revenue_per_gpu_hour=filler_revenue_per_gpu_hour) for i in range(4)]

    _run(spots)

    # a node with no measured average is unpaid, or once it is paid at its Secure-side rate it is in the cap pool too
    seeded: bool = hasattr(MinerLogLine, "spot_rate_seeded_from_secure_rate")
    paid: float = sum(s.gpu_count * (s.effective_rate or 0.0) for s in spots)
    assert paid == pytest.approx(64.0 if filler_revenue_per_gpu_hour is not None or seeded else 0.0)


def test_unpaid_spot_gpus_take_no_cap_slot():
    # a zero driver multiplier or a 0 filler average pays 0, so neither dilutes the paid node in the bucket
    paid = _spot("spot-paid", filler_revenue_per_gpu_hour=2.0)
    old_driver = _spot("spot-driver", filler_revenue_per_gpu_hour=2.0, nvidia_driver_version="535.104.05")
    no_filler_pay = _spot("spot-zero", filler_revenue_per_gpu_hour=0.0)

    incentive = _run([paid, old_driver, no_filler_pay])

    assert incentive.spot_count_by_bucket[("H100", 8)] == 8
    assert paid.effective_rate == pytest.approx(SPOT_FACTOR * 2.0)
    assert old_driver.effective_rate == no_filler_pay.effective_rate == 0


def test_spot_at_its_cap_is_not_diluted():
    spot = _spot(filler_revenue_per_gpu_hour=2.0)

    _run([spot])

    assert spot.spot_cap_multiplier == 1.0
    assert spot.effective_rate == pytest.approx(SPOT_FACTOR * 2.0)
    assert not any("Spot cap dilution applied" in m for m in _messages(spot, SPOT_LINE))


def test_secure_nodes_over_their_cap_do_not_dilute_spot():
    secures = [_node(f"secure-{i}") for i in range(4)]
    spot = _spot(filler_revenue_per_gpu_hour=2.0)

    incentive = _run([*secures, spot])

    assert secures[0].unrented_cap_multiplier == pytest.approx(8 / 32)
    assert incentive.spot_count_by_bucket[("H100", 8)] == 8
    assert spot.spot_cap_multiplier == 1.0
    assert spot.effective_rate == pytest.approx(SPOT_FACTOR * 2.0)


def test_the_filler_earnings_pool_scales_the_cap_diluted_spot_rates():
    # cap 8 of 16 spot GPUs halves each rate to 1.0; 16 GPUs x 1.0 = 16 $/h against 4 $/h of filler earnings
    spots = [
        _spot(f"spot-{i}", filler_revenue_per_gpu_hour=2.0, filler_revenue_usd_per_hour=4.0)
        for i in range(2)
    ]

    incentive = _run(spots)

    for spot in spots:
        assert spot.spot_cap_multiplier == pytest.approx(0.5)
        assert spot.spot_pool_multiplier == pytest.approx(4.0 / 16.0)
        assert spot.effective_rate == pytest.approx(SPOT_FACTOR * 2.0 * 0.5 * 4.0 / 16.0)
    assert sum(s.gpu_count * s.effective_rate for s in spots) == pytest.approx(SPOT_FACTOR * 4.0)
    _assert_pool_pays_exactly(incentive)


def test_spot_in_a_config_with_no_secure_idle_pay_gets_zero():
    spot = _spot(filler_revenue_per_gpu_hour=2.0)

    _run([spot], _config(cap=0))

    assert spot.incentive == 0
    assert ZeroIncentiveReason.NO_UNRENTED_CAPACITY_FOR_GPU_COUNT in _codes(spot)


def test_rented_spot_stays_out_of_both_pools():
    spot = _spot(is_rented=True, filler_revenue_per_gpu_hour=2.0)

    _run([spot])

    assert spot.incentive == 0
    assert _codes(spot) == [ZeroIncentiveReason.SPOT_TIER]


def test_rented_spot_earns_half_of_a_rented_secure_node(spot_rental_on):
    spot = _spot(is_rented=True)
    secure = _node("secure-1", is_rented=True)
    rates = scoring_rates({H100: 1.0}, tao_price=TAO_PRICE, alpha_rate=ALPHA_RATE, miner_pool_ratio=MINER_POOL_RATIO)
    incentive = RentalPriceIncentive(
        _config(), rates, {"hk": [spot, secure]}, {H100: 16}, policy=ScoringPolicy.current()
    )

    incentive.calculate_mining_scores()

    assert secure.incentive > 0
    assert spot.incentive == pytest.approx(SPOT_RENTAL_FACTOR * secure.incentive)
    assert spot.mining_score == pytest.approx(SPOT_RENTAL_FACTOR * secure.mining_score)
    assert _codes(spot) == []


def test_rented_spot_counts_in_the_gpu_denominator_only_when_it_earns(monkeypatch):
    results = {"hk": [_spot(is_rented=True), _node("secure-1", is_rented=True)]}

    monkeypatch.setattr(settings, "ENABLE_SPOT_RENTAL_INCENTIVE", False)
    incentive = RentalPriceIncentive(_config(), scoring_rates(), results, {}, policy=ScoringPolicy.current())
    assert incentive.get_snapshot().mining.total_gpu_model_count_map == {H100: 8}

    monkeypatch.setattr(settings, "ENABLE_SPOT_RENTAL_INCENTIVE", True)
    incentive = RentalPriceIncentive(_config(), scoring_rates(), results, {}, policy=ScoringPolicy.current())
    assert incentive.get_snapshot().mining.total_gpu_model_count_map == {H100: 16}


@pytest.mark.parametrize("flag_on, gpus", [(False, 8), (True, 16)], ids=["flag-off", "flag-on"])
def test_the_live_gpu_denominator_counts_rented_spot_only_when_it_earns(monkeypatch, flag_on, gpus):
    monkeypatch.setattr(settings, "ENABLE_SPOT_RENTAL_INCENTIVE", flag_on)
    spot = _spot(is_rented=True)
    spot.executor_info.port = 8081
    spot.executor_info.ssh_port = 2222  # its own machine: one SSH endpoint under two hotkeys is a duplicate
    results = {"hk-spot": [spot], "hk-secure": [_node("secure-1", is_rented=True)]}

    assert settle_cycle_results(results, {}) == {H100: gpus}


def test_the_rented_spot_score_log_carries_the_factor_and_the_final_score(spot_rental_on):
    spot = _spot(is_rented=True)
    secure = _node("secure-1", is_rented=True)
    rates = scoring_rates({H100: 1.0}, tao_price=TAO_PRICE, alpha_rate=ALPHA_RATE, miner_pool_ratio=MINER_POOL_RATIO)
    incentive = RentalPriceIncentive(
        _config(), rates, {"hk": [spot, secure]}, {H100: 16}, policy=ScoringPolicy.current()
    )

    incentive.calculate_executor_score(spot)
    incentive.calculate_executor_score(secure)

    spot_line = next(line for line in spot.incentive_logs if "Mining score is calculated" in line)
    secure_line = next(line for line in secure.incentive_logs if "Mining score is calculated" in line)
    assert "spot_rental_factor" in spot_line
    assert f'"mining_score": {spot.mining_score}' in spot_line
    assert "spot_rental_factor" not in secure_line


def test_rented_spot_as_a_restriction_still_earns_nothing(spot_rental_on):
    spot = _spot(is_rented=True, is_on_spot_pay_list=False)

    _run([spot, _node("secure-1", is_rented=True)])

    assert spot.incentive == 0
    assert _codes(spot) == [ZeroIncentiveReason.SPOT_TIER]


def test_spot_rental_flag_leaves_an_idle_spot_node_on_spot_pay(spot_rental_on):
    spot = _spot(filler_revenue_per_gpu_hour=2.0)

    _run([spot, _node("secure-1")])

    assert spot.spot_pay_candidate is True
    assert spot.effective_rate == pytest.approx(SPOT_FACTOR * 2.0)
    assert _codes(spot) == []


def _split_config() -> IncentiveConfig:
    return IncentiveConfig(
        rental_incentive_gpu_types=["H100"],
        max_unrented_gpus={"H100": {8: BUCKET_CAP, 1: BUCKET_CAP}},
        rental_prices_per_hour={H100: HOURLY_RATE},
        gpu_count_custom_prices={"*": {"*": DEFAULT_PRICE}},
    )


def _split_spot(**overrides) -> JobResult:
    # 4 of 8 GPUs rented in 1-GPU splits; the average is the node's 8x configuration's
    return _spot(
        "split-spot",
        **{
            "is_rented": True,
            "rented_gpu_count": 4,
            "supports_gpu_splitting": True,
            "gpu_splitting_min_count": 1,
            "filler_revenue_per_gpu_hour": 2.0,
            **overrides,
        },
    )


def test_the_free_remainder_of_a_partially_rented_spot_node_takes_spot_idle_pay():
    split = _split_spot()

    incentive = _run([split], _split_config())

    # only the 4 free GPUs are a spot pay candidate, rated at the 1-GPU split tier
    [(_, free)] = incentive._spot_pay_candidates
    assert free.is_split_remainder and free.gpu_count == 4
    assert free.effective_rate == pytest.approx(SPOT_FACTOR * 2.0)
    assert split.incentive_idle > 0
    # the rented part earns no rental incentive with the spot rental flag off
    assert split.incentive_rented == 0
    assert split.incentive == pytest.approx(split.incentive_idle)
    assert split.gpu_count == 8
    assert ZeroIncentiveReason.SPOT_NO_FILLER_REVENUE_FOR_GPU_CONFIG not in _codes(split)


def test_a_spot_remainder_ceiling_takes_the_floor_as_a_secure_remainder_takes_it():
    # DAH-8593: a secure remainder is paid max(its rate, 0.8 x 20), so the spot one gets at most 0.8 x that
    split = _split_spot(filler_revenue_per_gpu_hour=20.0, filler_revenue_per_gpu_hour_at_secure_sample=20.0)

    incentive = _run([split], _split_config())

    [(_, free)] = incentive._spot_pay_candidates
    assert free.effective_rate == pytest.approx(rental_price.SPOT_IDLE_SECURE_RATE_SHARE * FLOOR_FACTOR * 20.0)


def test_a_spot_remainder_and_its_rented_part_are_each_paid_once(spot_rental_on):
    split = _split_spot()
    rates = scoring_rates({H100: 1.0}, tao_price=TAO_PRICE, alpha_rate=ALPHA_RATE, miner_pool_ratio=MINER_POOL_RATIO)
    incentive = RentalPriceIncentive(
        _split_config(), rates, {"hk": [split]}, {H100: 8}, policy=ScoringPolicy.current()
    )

    incentive.calculate_mining_scores()

    # the rented 4 GPUs earn rental incentive only, the free 4 spot idle pay only
    [(_, free)] = incentive._spot_pay_candidates
    assert free.gpu_count == 4 and not free.is_rented
    assert rental_price.earns_spot_rental_incentive(free) is False
    assert incentive._unbucketed_rental_cost == pytest.approx(4 * SPOT_FACTOR * 2.0)
    assert split.incentive_rented > 0
    assert split.incentive_idle > 0
    assert split.incentive == pytest.approx(split.incentive_rented + split.incentive_idle)


def test_a_spot_remainder_without_a_lium_filler_is_not_paid():
    split = _split_spot(has_lium_filler=False)

    incentive = _run([split], _split_config())

    assert incentive._spot_pay_candidates == []
    assert split.incentive == 0
    assert ZeroIncentiveReason.SPOT_WITHOUT_LIUM_FILLER in _codes(split)


def test_a_spot_remainder_below_the_port_floor_is_not_paid():
    split = _split_spot(spec={"available_port_count": 2})

    incentive = _run([split], _split_config())

    assert incentive._spot_pay_candidates == []
    assert split.incentive == 0
    assert ZeroIncentiveReason.PORT_LIMITED_REMAINDER in _codes(split)


def test_a_spot_remainder_is_paid_only_for_its_splits_with_a_free_port():
    # 4 free 1-GPU splits, 3 free ports: 3 GPUs paid, the merged row still reports 8
    split = _split_spot(spec={"available_port_count": 3})

    incentive = _run([split], _split_config())

    [(_, free)] = incentive._spot_pay_candidates
    assert free.gpu_count == 3
    assert split.gpu_count == 8
    assert split.incentive_idle > 0


def test_spot_blocked_by_another_exclusion_is_not_paid():
    spot = _spot(is_provider_banned=True, filler_revenue_per_gpu_hour=2.0)

    _run([spot])

    assert spot.incentive == 0
    assert spot.spot_pay_candidate is False
    assert _codes(spot) == [ZeroIncentiveReason.BANNED_NETWORK_ABUSE]


def test_a_spot_node_off_the_pay_list_is_scored_as_before():
    # a banned, pinned or no-incentive-rental node: spot, but not on the spot pay list
    def cycle() -> list[JobResult]:
        return [
            _spot("restricted", is_on_spot_pay_list=False, filler_revenue_per_gpu_hour=2.0),
            _node("secure-1"),
        ]

    off = _without_filler_averages(cycle())
    _run(off)
    on = cycle()
    _run(on)

    assert on[0].incentive == 0
    assert on[0].spot_pay_candidate is False
    assert _codes(on[0]) == [ZeroIncentiveReason.SPOT_TIER]
    assert on[0].incentive_logs == off[0].incentive_logs
    assert on[1].incentive == pytest.approx(off[1].incentive)


def test_a_spot_result_built_without_the_providers_choice_is_not_paid():
    spot = _node("spot-1", is_spot=True, has_lium_filler=True, filler_revenue_per_gpu_hour=2.0)

    _run([spot])

    assert spot.is_on_spot_pay_list is False
    assert spot.incentive == 0
    assert _codes(spot) == [ZeroIncentiveReason.SPOT_TIER]


# ── secure floor ─────────────────────────────────────────────────────────────


def _over_cap_cycle(filler_revenue: float | None) -> list[JobResult]:
    # two 8x nodes in an 8-GPU bucket: cap multiplier 0.5, diluted rate HOURLY_RATE / 2
    return [
        _node("secure-1", filler_revenue_per_gpu_hour=filler_revenue),
        _node("secure-2", filler_revenue_per_gpu_hour=filler_revenue),
    ]


def test_floor_lifts_a_diluted_rate_after_dilution():
    incentive = _run(_over_cap_cycle(8.0))

    for node in incentive.job_results["hk"]:
        assert node.unrented_cap_multiplier == 0.5
        assert node.effective_rate == HOURLY_RATE * 0.5
        assert node.floor_top_up_rate == pytest.approx(FLOOR_FACTOR * 8.0 - HOURLY_RATE * 0.5)
        assert _paid_rate(node) == pytest.approx(FLOOR_FACTOR * 8.0)
        [line] = _logged(node, FLOOR_APPLIED)
        assert line["diluted_rate"] == HOURLY_RATE * 0.5
        assert line["floored_rate"] == pytest.approx(FLOOR_FACTOR * 8.0)
    _assert_pool_pays_exactly(incentive)


def test_floor_is_0p8x_default_job_earnings_when_the_cap_cuts_the_rate_below_it():
    # DAH-8593: 2 slots, 10 nodes: the rate is cut to 0.2 x HOURLY_RATE = 2.0; jobs earn 5.0, so the node gets 4.0
    nodes = [_node(f"secure-{i}", filler_revenue_per_gpu_hour=5.0) for i in range(10)]

    incentive = _run(nodes, _config(cap=16))

    for node in nodes:
        assert node.effective_rate == pytest.approx(HOURLY_RATE * 0.2)
        assert _paid_rate(node) == pytest.approx(0.8 * 5.0)
    _assert_pool_pays_exactly(incentive)


def test_floor_lifts_above_the_listed_rate():
    incentive = _run(_over_cap_cycle(4 * HOURLY_RATE))

    for node in incentive.job_results["hk"]:
        assert node.hourly_rate == HOURLY_RATE
        assert node.effective_rate == HOURLY_RATE * 0.5
        assert _paid_rate(node) == pytest.approx(FLOOR_FACTOR * 4 * HOURLY_RATE)
    _assert_pool_pays_exactly(incentive)


def test_floor_leaves_a_bucket_with_no_capacity_at_zero():
    config = IncentiveConfig(
        rental_incentive_gpu_types=["H100"],
        max_unrented_gpus={"H100": {8: BUCKET_CAP, 1: 0}},
        rental_prices_per_hour={H100: HOURLY_RATE},
        gpu_count_custom_prices={"*": {"*": DEFAULT_PRICE}},
    )
    no_capacity = _node("secure-1x", gpu_count=1, filler_revenue_per_gpu_hour=8.0)

    incentive = _run([*_over_cap_cycle(8.0), no_capacity], config)

    assert no_capacity.max_cap == 0
    assert no_capacity.effective_rate == 0
    assert no_capacity.incentive == 0
    _assert_pool_pays_exactly(incentive)


def test_floor_below_the_diluted_rate_changes_nothing():
    incentive = _run(_over_cap_cycle(2.0))

    for node in incentive.job_results["hk"]:
        assert node.effective_rate == HOURLY_RATE * 0.5
        assert node.floor_top_up_rate is None
        assert not _logged(node, FLOOR_APPLIED)
    _assert_pool_pays_exactly(incentive)


def test_floor_without_an_average_changes_nothing():
    incentive = _run(_over_cap_cycle(None))

    for node in incentive.job_results["hk"]:
        assert node.effective_rate == HOURLY_RATE * 0.5


def test_floor_keeps_the_nodes_own_penalties():
    incentive = _run(
        [
            _node("secure-1", filler_revenue_per_gpu_hour=8.0, sysbox_runtime=False),
            _node("secure-2", filler_revenue_per_gpu_hour=8.0),
        ]
    )

    penalised, full = incentive.job_results["hk"]
    assert penalised.effective_rate == 0
    assert _paid_rate(penalised) == 0
    assert _paid_rate(full) == pytest.approx(FLOOR_FACTOR * 8.0)
    _assert_pool_pays_exactly(incentive)


def test_a_floored_node_below_the_minimum_driver_adds_no_floor_cost():
    incentive = _run(
        [
            _node("old-driver", filler_revenue_per_gpu_hour=8.0, nvidia_driver_version="535.104.05"),
            _node("secure-2", filler_revenue_per_gpu_hour=8.0),
        ]
    )

    old_driver, full = incentive.job_results["hk"]
    assert old_driver.driver_multiplier == 0
    assert old_driver.incentive == 0
    assert _paid_rate(full) == pytest.approx(FLOOR_FACTOR * 8.0)
    assert incentive._unbucketed_rental_cost == pytest.approx(8 * (FLOOR_FACTOR * 8.0 - HOURLY_RATE * 0.5))
    _assert_pool_pays_exactly(incentive)


def test_a_secure_node_with_no_default_job_on_it_gets_no_floor():
    # DAH-8593: the floor pays for what the Default Job earns on the node, so a node with none keeps its rate
    with_job, without_job = (
        _node(f"secure-{i}", has_lium_filler=has_job, filler_revenue_per_gpu_hour=2 * HOURLY_RATE)
        for i, has_job in enumerate((True, False))
    )

    incentive = _run([with_job, without_job])

    assert with_job.floor_top_up_rate > 0
    assert not without_job.floor_top_up_rate
    assert incentive._unbucketed_rental_cost == pytest.approx(8 * with_job.floor_top_up_rate)


def test_floor_lifts_the_free_remainder_of_a_partially_rented_split_node(
    monkeypatch
):
    config = IncentiveConfig(
        rental_incentive_gpu_types=["H100"],
        max_unrented_gpus={"H100": {8: BUCKET_CAP, 1: 1}},
        rental_prices_per_hour={H100: HOURLY_RATE},
        gpu_count_custom_prices={"*": {"*": DEFAULT_PRICE}},
    )
    # the average is the whole 8x configuration's; the 4 free GPUs are rated at the 1x tier
    split = _node(
        "split-1",
        is_rented=True,
        rented_gpu_count=4,
        supports_gpu_splitting=True,
        gpu_splitting_min_count=1,
        filler_revenue_per_gpu_hour=8.0,
    )

    incentive = _run([split], config)

    free = split.incentive_formula_inputs["unrented"]
    assert free["unrented_cap_multiplier"] == 0.25
    assert free["effective_rate"] == HOURLY_RATE * 0.25
    # DAH-8593: the 4 free GPUs are topped up from 0.25 x the rate to 0.8 x what Default Jobs earn
    top_up = FLOOR_FACTOR * 8.0 - HOURLY_RATE * 0.25
    assert free["floor_top_up_rate"] == pytest.approx(top_up)
    assert incentive._unbucketed_rental_cost == pytest.approx(4 * top_up)
    assert incentive.unbucketed_share > 0


def test_spot_pay_and_the_floor_apply_together():
    both = _run([*_over_cap_cycle(8.0), _spot(filler_revenue_per_gpu_hour=2.0)])
    assert [_paid_rate(n) for n in both.job_results["hk"]] == pytest.approx(
        [FLOOR_FACTOR * 8.0, FLOOR_FACTOR * 8.0, SPOT_FACTOR * 2.0]
    )
    _assert_pool_pays_exactly(both)


def _messages(result: JobResult, marker: str) -> list[str]:
    return [
        line.partition(" >>> ")[0]
        for line in result.incentive_logs
        if line.startswith(marker) or f'"event": "{marker}"' in line
    ]


def test_the_spot_factor_moves_spot_pay_alone(monkeypatch):
    monkeypatch.setattr(rental_price, "FILLER_REVENUE_PAY_FACTOR", 0.5)

    incentive = _run([*_over_cap_cycle(8.0), _spot(filler_revenue_per_gpu_hour=2.0)])

    secure_1, secure_2, spot = incentive.job_results["hk"]
    assert spot.effective_rate == pytest.approx(0.5 * 2.0)
    assert _logged(spot, SPOT_LINE)[0]["filler_rate"] == pytest.approx(0.5 * 2.0)
    assert "min(0.5 * filler_revenue_per_gpu_hour" in _messages(spot, SPOT_LINE)[0]
    assert [_paid_rate(secure_1), _paid_rate(secure_2)] == pytest.approx([FLOOR_FACTOR * 8.0] * 2)
    assert f"below {FLOOR_FACTOR:g} x the" in _messages(secure_1, FLOOR_APPLIED)[0]
    _assert_pool_pays_exactly(incentive)


def test_the_floor_factor_moves_the_floor_alone(monkeypatch):
    monkeypatch.setattr(rental_price, "SECURE_FILLER_REVENUE_FLOOR_FACTOR", 0.8)

    incentive = _run([*_over_cap_cycle(8.0), _spot(filler_revenue_per_gpu_hour=2.0)])
    at_cap = _run(_over_cap_cycle(8.0), tao_price=AT_CAP_TAO_PRICE)

    secure_1, secure_2, spot = incentive.job_results["hk"]
    assert [_paid_rate(secure_1), _paid_rate(secure_2)] == pytest.approx([0.8 * 8.0] * 2)
    assert "below 0.8 x the" in _messages(secure_1, FLOOR_APPLIED)[0]
    assert spot.effective_rate == pytest.approx(SPOT_FACTOR * 2.0)
    assert f"min({SPOT_FACTOR:g} * filler_revenue_per_gpu_hour" in _messages(spot, SPOT_LINE)[0]
    assert _messages(at_cap.job_results["hk"][0], FLOOR_NOT_PAID)[0].startswith("Unrented incentive: 0.8 x the")
    _assert_pool_pays_exactly(incentive)


# ── no cap: paid on top of the burn-capped rental share ──────────────────────


def _mixed_cycle() -> list[JobResult]:
    # 8-GPU bucket: three 8x nodes against a cap of 8 (multiplier 1/3); two have a filler average
    return [
        _node("secure-1x", gpu_count=1),
        _node("secure-a", filler_revenue_per_gpu_hour=8.0),
        _node("secure-b", filler_revenue_per_gpu_hour=8.0),
        _node("secure-c"),
        _spot(filler_revenue_per_gpu_hour=2.0),
    ]


def _mixed_config() -> IncentiveConfig:
    return IncentiveConfig(
        rental_incentive_gpu_types=["H100"],
        max_unrented_gpus={"H100": {8: BUCKET_CAP, 1: BUCKET_CAP}},
        rental_prices_per_hour={H100: HOURLY_RATE},
        gpu_count_custom_prices={"*": {"*": DEFAULT_PRICE}},
    )


@pytest.mark.parametrize("tao_price", [TAO_PRICE, AT_CAP_TAO_PRICE], ids=["below-cap", "at-cap"])
@pytest.mark.parametrize("spot_rental_incentive", [False, True], ids=["spot-rental-off", "spot-rental-on"])
def test_non_spot_idle_pay_is_identical_with_or_without_spot_pay_and_the_floor(
    monkeypatch, spot_rental_incentive, tao_price
):
    monkeypatch.setattr(settings, "ENABLE_SPOT_RENTAL_INCENTIVE", spot_rental_incentive)
    off = _run(_without_filler_averages(_mixed_cycle()), _mixed_config(), tao_price=tao_price)
    on = _run(_mixed_cycle(), _mixed_config(), tao_price=tao_price)

    assert on.total_rental_cost == off.total_rental_cost
    assert on.rental_share == off.rental_share
    if tao_price == AT_CAP_TAO_PRICE:
        assert on.rental_share_raw > on.total_burn_emission
        assert on.rental_share == on.total_burn_emission
    for before, after in zip(off.job_results["hk"][:4], on.job_results["hk"][:4], strict=True):
        if after.floor_top_up_rate is None:
            assert after.incentive == before.incentive
            # the extras are paid out of the burn remainder; every other input is unchanged
            inputs_after, inputs_before = (
                after.incentive_formula_inputs,
                before.incentive_formula_inputs,
            )
            assert inputs_after.pop("burn_share") == pytest.approx(
                inputs_before.pop("burn_share") - on.unbucketed_share
            )
            assert inputs_after == inputs_before
        else:
            # a floored node keeps its diluted pay; only the top-up is added, from the share on top
            assert after.incentive - _top_up_pay(on, after) == pytest.approx(before.incentive)
    _assert_pool_pays_exactly(on)


def test_the_paid_share_rises_by_exactly_spot_pay_and_floor_top_ups(monkeypatch):
    off = _run(_without_filler_averages(_mixed_cycle()), _mixed_config())
    on = _run(_mixed_cycle(), _mixed_config())

    spot_pay = 8 * SPOT_FACTOR * 2.0
    floor_top_ups = 2 * 8 * (FLOOR_FACTOR * 8.0 - HOURLY_RATE / 3)
    assert on._unbucketed_rental_cost == pytest.approx(spot_pay + floor_top_ups)
    extra_share = (spot_pay + floor_top_ups) * _share_per_usd_hour(TAO_PRICE)
    assert on.rental_share == off.rental_share
    assert on.unbucketed_share == pytest.approx(extra_share)
    assert on.rental_share + on.unbucketed_share - off.rental_share == pytest.approx(extra_share)
    assert on.burn_share == pytest.approx(off.burn_share - extra_share)
    _assert_pool_pays_exactly(on)


def test_extras_past_the_whole_pool_are_clamped_and_only_they_shrink(monkeypatch, caplog):
    def cycle() -> list[JobResult]:
        return [*_over_cap_cycle(8.0), _spot(filler_revenue_per_gpu_hour=2.0)]

    burn_emission = ScoringPolicy.current().total_burn_emission
    tao_price = _half_clamp_tao_price()

    off = _run(_without_filler_averages(cycle()), tao_price=tao_price)
    with caplog.at_level(logging.WARNING):
        on = _run(cycle(), tao_price=tao_price)

    clamped = [r for r in caplog.records if "clamped to the incentive pool" in r.message]
    assert len(clamped) == 1
    assert on.rental_share == off.rental_share < burn_emission
    assert on.unbucketed_share == pytest.approx(on.unbucketed_share_raw / 2)
    assert on.mining_share + on.rental_share + on.unbucketed_share == pytest.approx(1.0)
    assert on.burn_share == pytest.approx(0.0, abs=1e-12)
    secure_a, secure_b, spot = on.job_results["hk"]
    per_usd_unclamped = on.unbucketed_share_raw / on._unbucketed_rental_cost
    assert spot.incentive == pytest.approx(per_usd_unclamped * 8 * spot.effective_rate / 2)
    for before, after in zip(off.job_results["hk"][:2], (secure_a, secure_b), strict=True):
        assert after.incentive - _top_up_pay(on, after) == pytest.approx(before.incentive)
        assert _top_up_pay(on, after) == pytest.approx(
            per_usd_unclamped * 8 * after.floor_top_up_rate / 2
        )
    _assert_pool_pays_exactly(on)


@pytest.mark.parametrize("burn_emission", [None, 0.3], ids=["default-burn", "burn-0.3"])
def test_at_the_burn_cap_the_pool_has_no_room_left_for_extras(monkeypatch, caplog, burn_emission):
    if burn_emission is not None:
        monkeypatch.setattr("core.config.get_total_burn_emission", lambda: burn_emission)

    with caplog.at_level(logging.WARNING):
        on = _run(_mixed_cycle(), _mixed_config(), tao_price=AT_CAP_TAO_PRICE)

    if burn_emission is not None:
        assert on.total_burn_emission == burn_emission
    # the mining share is 1 - burn emission, so a capped rental share leaves the pool full
    assert on.mining_share + on.total_burn_emission == pytest.approx(1.0)
    assert on.rental_share == on.total_burn_emission
    assert on.unbucketed_share == 0.0
    assert on.burn_share == 0.0
    assert on.unbucketed_paid_fraction == 0.0
    *secure, spot = on.job_results["hk"]
    assert spot.incentive == 0.0
    assert _codes(spot) == [ZeroIncentiveReason.SPOT_NO_HEADROOM_AT_BURN_CAP]
    assert _logged(spot, SPOT_LINE) == []
    floored = [n for n in secure if n.floor_top_up_rate]
    assert len(floored) == 2
    for node in floored:
        # a floored node earns its diluted rate; the top-up has no room and says so
        assert _logged(node, FLOOR_APPLIED) == []
        assert len(_logged(node, FLOOR_NOT_PAID)) == 1
        assert _codes(node) == []
    assert len([r for r in caplog.records if "clamped to the incentive pool" in r.message]) == 1
    _assert_pool_pays_exactly(on)


@pytest.mark.parametrize(
    "zero_rate_spot, own_reason",
    [
        (
            dict(gpu_model="NVIDIA H200"),
            ZeroIncentiveReason.GPU_MODEL_NOT_ELIGIBLE_FOR_UNRENTED_INCENTIVE,
        ),
        (dict(gpu_count=1), ZeroIncentiveReason.NO_UNRENTED_CAPACITY_FOR_GPU_COUNT),
        (dict(nvidia_driver_version="535.104.05"), ZeroIncentiveReason.NVIDIA_DRIVER_BELOW_MINIMUM),
    ],
    ids=["model-outside-the-program", "zero-cap-tier", "low-driver"],
)
def test_a_zero_rate_spot_node_at_the_cap_keeps_only_its_own_reason(
    zero_rate_spot, own_reason
):
    config = IncentiveConfig(
        rental_incentive_gpu_types=["H100"],
        max_unrented_gpus={"H100": {8: BUCKET_CAP, 1: 0}},
        rental_prices_per_hour={H100: HOURLY_RATE},
        gpu_count_custom_prices={"*": {"*": DEFAULT_PRICE}},
    )
    paid = _spot("spot-paid", filler_revenue_per_gpu_hour=2.0)
    zero_rate = _spot("spot-zero", filler_revenue_per_gpu_hour=2.0, **zero_rate_spot)

    incentive = _run([_node("secure-1"), paid, zero_rate], config, tao_price=AT_CAP_TAO_PRICE)

    assert incentive.unbucketed_share_raw > 0
    assert incentive.unbucketed_share == 0.0
    assert _codes(paid) == [ZeroIncentiveReason.SPOT_NO_HEADROOM_AT_BURN_CAP]
    assert zero_rate.effective_rate == 0
    assert zero_rate.incentive == 0
    assert _codes(zero_rate) == [own_reason]


def test_a_price_outage_reports_no_burn_cap_reason_or_note(caplog):
    with caplog.at_level(logging.WARNING):
        incentive = _run(
            [*_over_cap_cycle(8.0), _spot(filler_revenue_per_gpu_hour=2.0)], tao_price=None
        )

    # no price: every share is 0, but the rental share is not at the burn cap
    assert incentive.rental_share == 0
    assert incentive.unbucketed_share_raw == incentive.unbucketed_share == 0
    assert incentive._unbucketed_rental_cost > 0
    for node in incentive.job_results["hk"]:
        assert node.incentive == 0
        assert ZeroIncentiveReason.SPOT_NO_HEADROOM_AT_BURN_CAP not in _codes(node)
        assert _logged(node, FLOOR_NOT_PAID) == []
        assert _logged(node, FLOOR_APPLIED) == []
    assert [r for r in caplog.records if "clamped to the incentive pool" in r.message] == []


def test_usd_components_keep_their_targets_at_sixty_percent_miner_allocation():
    nodes = [*_over_cap_cycle(8.0), _spot(filler_revenue_per_gpu_hour=2.0), _half_clamp_flex()]
    rates = scoring_rates(tao_price=TAO_PRICE, alpha_rate=ALPHA_RATE, miner_pool_ratio=0.60)
    incentive = RentalPriceIncentive(_config(), rates, {"hk": nodes}, {}, policy=ScoringPolicy.current())

    incentive.calculate_mining_scores(observe_portions=cycle_monitor())

    for node in nodes:
        assert node.incentive_formula_inputs["fixed_ratio"] == pytest.approx(0.60)
        paid_usd = node.incentive * TEMPO * TAO_PRICE * ALPHA_RATE * 0.60
        assert paid_usd == pytest.approx(_paid_rate(node) * node.gpu_count * TEMPO * SECONDS_PER_BLOCK / 3600)
    assert nodes[0].floor_top_up_rate > 0
    assert nodes[-1].flex_spot_half_rate > 0


def test_spot_and_floored_nodes_publish_both_terms_of_the_formula():
    incentive = _run(
        [*_over_cap_cycle(8.0), _node("plain-1x", gpu_count=1), _spot(filler_revenue_per_gpu_hour=2.0)],
        _mixed_config(),
    )
    floored, _, plain, spot = incentive.job_results["hk"]
    unbucketed_cost = 8 * SPOT_FACTOR * 2.0 + 2 * 8 * (FLOOR_FACTOR * 8.0 - HOURLY_RATE * 0.5)

    def rental_term(inputs: dict) -> float:
        return inputs["rental_share"] * inputs["gpu_count"] * inputs["effective_rate"] / inputs["total_rental_cost"]

    def unbucketed_term(inputs: dict) -> float:
        return (
            inputs["unbucketed_share"] * inputs["gpu_count"] * inputs["floor_top_up_rate"]
            / inputs["unbucketed_rental_cost"]
        )

    floored_inputs = floored.incentive_formula_inputs
    assert floored.incentive_formula_version == spot.incentive_formula_version == "rental_price_v2"
    assert floored_inputs["unbucketed_share"] == incentive.unbucketed_share > 0
    assert floored_inputs["unbucketed_rental_cost"] == pytest.approx(unbucketed_cost)
    assert floored_inputs["effective_rate"] == HOURLY_RATE * 0.5
    assert floored_inputs["floor_top_up_rate"] == pytest.approx(FLOOR_FACTOR * 8.0 - HOURLY_RATE * 0.5)
    assert "spot_pay" not in floored_inputs
    assert rental_term(floored_inputs) + unbucketed_term(floored_inputs) == pytest.approx(floored.incentive)

    spot_inputs = spot.incentive_formula_inputs
    assert spot_inputs["spot_pay"] is True
    assert spot_inputs["unbucketed_share"] == incentive.unbucketed_share
    assert spot_inputs["unbucketed_rental_cost"] == pytest.approx(unbucketed_cost)
    assert spot_inputs["floor_top_up_rate"] == spot_inputs["effective_rate"] == pytest.approx(SPOT_FACTOR * 2.0)
    # a spot node is paid the unbucketed term alone
    assert unbucketed_term(spot_inputs) == pytest.approx(spot.incentive)

    for key in ("unbucketed_share", "unbucketed_rental_cost", "floor_top_up_rate", "spot_pay"):
        assert key not in plain.incentive_formula_inputs


def _half_clamp_flex() -> JobResult:
    averages: dict = {"filler_revenue_per_gpu_hour": 8.0, "filler_revenue_per_gpu_hour_at_spot_sample": 2.0}
    return _node("flex-1", is_flex=True, has_lium_filler=True, **averages)


@pytest.mark.parametrize("flex_nodes", [0, 1], ids=["no-flex", "a-flex-node"])
@pytest.mark.parametrize(
    "tao_price", [TAO_PRICE, "half-clamp", AT_CAP_TAO_PRICE], ids=["below-clamp", "clamped", "at-cap"]
)
def test_the_logged_formulas_reproduce_the_paid_incentive(tao_price, flex_nodes):
    if tao_price == "half-clamp":
        tao_price = _half_clamp_tao_price(flex_nodes)
    cycle = [*_over_cap_cycle(8.0), _spot(filler_revenue_per_gpu_hour=2.0), *[_half_clamp_flex()] * flex_nodes]
    incentive = _run(cycle, tao_price=tao_price)

    for node in incentive.job_results["hk"]:
        assert _incentive_from_logged_formulas(node) == pytest.approx(node.incentive, rel=1e-12, abs=1e-15)
        for f in _logged(node, RENTAL_LINE):
            # the rental line is the bucket part alone, at the listed or diluted rate
            assert f["effective_rate"] == node.effective_rate
            assert f["effective_rate"] <= f["hourly_rate"]
        for f in _logged(node, FLOOR_APPLIED):
            assert f["incentive"] == pytest.approx(node.incentive)
            assert f["top_up_incentive"] == pytest.approx(_top_up_pay(incentive, node))
            assert f["paid_fraction"] == pytest.approx(incentive.unbucketed_paid_fraction)
        for f in _logged(node, SPOT_LINE) + _logged(node, FLEX_ABOVE_BUCKET_RATE):
            assert f["paid_fraction"] == pytest.approx(incentive.unbucketed_paid_fraction)
    assert sum(len(_logged(node, FLEX_ABOVE_BUCKET_RATE)) for node in cycle) == flex_nodes
    expected_fraction = {TAO_PRICE: 1.0, AT_CAP_TAO_PRICE: 0.0}.get(tao_price, 0.5)
    assert incentive.unbucketed_paid_fraction == pytest.approx(expected_fraction)
    _assert_pool_pays_exactly(incentive)


@pytest.mark.parametrize("tao_price", [TAO_PRICE, AT_CAP_TAO_PRICE], ids=["below-cap", "at-cap"])
def test_monitoring_splits_the_rental_pool_by_the_bucket_rate(caplog, tao_price):
    with caplog.at_level(logging.INFO):
        incentive = _run(_over_cap_cycle(8.0), tao_price=tao_price)

    def logged(prefix: str) -> list[dict]:
        return [r.msg.extra for r in caplog.records if str(r.msg).startswith(prefix)]

    summaries = logged("Unrented_bucket_summary")
    assert [s["bucket_key"] for s in summaries] == ["H100_8"]
    assert summaries[0]["share_of_rental_pool"] == pytest.approx(1.0)
    assert summaries[0]["cost_per_h"] == pytest.approx(incentive.total_rental_cost)
    # the splits add up to the burn emission only with the unbucketed share in them
    assert incentive._unbucketed_rental_cost > 0
    for line in (*logged("Incentive_results"), *logged("Final emission splits calculated")):
        assert line["unbucketed_share"] == incentive.unbucketed_share
        assert line["unbucketed_rental_cost"] == incentive._unbucketed_rental_cost
        assert line["rental_share"] + line["burn_share"] + line["unbucketed_share"] == pytest.approx(
            incentive.total_burn_emission
        )
    assert len(logged("Incentive_results")) == len(logged("Final emission splits calculated")) == 1


def test_monitoring_defaults_to_no_unbucketed_share(caplog):
    incentive = _run(_over_cap_cycle(8.0))

    caplog.clear()
    with caplog.at_level(logging.INFO):
        log_for_monitoring(incentive.job_results, 0.0, incentive.unrented_count_by_bucket)

    (line,) = [r.msg.extra for r in caplog.records if str(r.msg).startswith("Incentive_results")]
    assert (line["unbucketed_share"], line["unbucketed_rental_cost"]) == (0.0, 0.0)


def test_an_unpriced_capped_model_gets_no_floor():
    config = IncentiveConfig(
        rental_incentive_gpu_types=["H100", "H200"],
        max_unrented_gpus={"H100": {8: BUCKET_CAP}, "H200": {8: BUCKET_CAP}},
        rental_prices_per_hour={H100: HOURLY_RATE},
        gpu_count_custom_prices={"*": {"*": DEFAULT_PRICE}},
    )
    unpriced = _node("h200-1", gpu_model="NVIDIA H200", filler_revenue_per_gpu_hour=8.0)

    incentive = _run([*_over_cap_cycle(8.0), unpriced], config)

    assert unpriced.eligible_for_rental_share is True
    assert unpriced.max_cap == BUCKET_CAP
    assert unpriced.hourly_rate == 0
    assert unpriced.floor_top_up_rate is None
    assert unpriced.incentive == 0
    assert incentive._unbucketed_rental_cost == pytest.approx(2 * 8 * (FLOOR_FACTOR * 8.0 - HOURLY_RATE * 0.5))
    _assert_pool_pays_exactly(incentive)


def test_snapshot_carries_the_unbucketed_cost():
    incentive = _run([_spot(filler_revenue_per_gpu_hour=2.0), _node("secure-1")])

    snapshot = incentive.get_snapshot()

    assert snapshot.rental.unbucketed_rental_cost == pytest.approx(8 * SPOT_FACTOR * 2.0)
    assert snapshot.rental.total_rental_cost == pytest.approx(8 * HOURLY_RATE)
    assert snapshot.burn_share == pytest.approx(
        incentive.total_burn_emission - snapshot.rental_share - incentive.unbucketed_share
    )
    seeded = RentalPriceIncentive(
        _config(), scoring_rates(), {}, {}, policy=ScoringPolicy.current(), snapshot=snapshot
    )
    assert seeded._unbucketed_rental_cost == snapshot.rental.unbucketed_rental_cost


def test_an_estimate_from_the_snapshot_is_not_scaled_by_spot_pay(caplog):
    def estimate_from(incentive: RentalPriceIncentive):
        seeded = RentalPriceIncentive(
            _config(), scoring_rates(), {}, {}, policy=ScoringPolicy.current(), snapshot=incentive.get_snapshot()
        )
        return seeded.estimate_executor(ExecutorEstimateParams(gpu_model=H100, gpu_count=8))

    off = _run(
        _without_filler_averages([_spot(filler_revenue_per_gpu_hour=2.0), _node("secure-1")]),
        tao_price=AT_CAP_TAO_PRICE,
    )
    on = _run(
        [_spot(filler_revenue_per_gpu_hour=2.0), _node("secure-1")], tao_price=AT_CAP_TAO_PRICE
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        estimate_on = estimate_from(on)
    estimate_off = estimate_from(off)

    assert estimate_on.incentive == estimate_off.incentive
    assert estimate_on.total_rental_cost == estimate_off.total_rental_cost
    # the live cycle logged the clamp once; an estimate seeded from it does not repeat it
    assert [r for r in caplog.records if "clamped to the incentive pool" in r.message] == []


# ── the backend's per-configuration average ──────────────────────────────────


def _rented_data(*entries: FillerRevenueByGpuConfig) -> RentedExecutorsResponse:
    return RentedExecutorsResponse(executors={}, filler_revenue_by_gpu_config=list(entries))


def test_average_is_read_for_the_exact_configuration():
    data = _rented_data(
        FillerRevenueByGpuConfig(
            base_model="H100", gpu_count=8, usd_per_gpu_hour=2.0, gpu_hours=100
        ),
        FillerRevenueByGpuConfig(
            base_model="H100", gpu_count=1, usd_per_gpu_hour=3.0, gpu_hours=100
        ),
    )

    assert data.get_filler_revenue_per_gpu_hour("H100", 8, 24) == 2.0
    assert data.get_filler_revenue_per_gpu_hour("H100", 1, 24) == 3.0
    assert data.get_filler_revenue_per_gpu_hour("H100", 4, 24) is None
    assert data.get_filler_revenue_per_gpu_hour("H200", 8, 24) is None
    assert data.get_filler_revenue_per_gpu_hour(None, 8, 24) is None


def test_thin_sample_reads_as_no_average():
    data = _rented_data(
        FillerRevenueByGpuConfig(base_model="H100", gpu_count=8, usd_per_gpu_hour=2.0, gpu_hours=24)
    )

    assert data.get_filler_revenue_per_gpu_hour("H100", 8, 24) == 2.0
    assert data.get_filler_revenue_per_gpu_hour("H100", 8, 24.5) is None


@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf])
def test_unusable_average_reads_as_no_average(value):
    data = _rented_data(
        FillerRevenueByGpuConfig(
            base_model="H100", gpu_count=8, usd_per_gpu_hour=value, gpu_hours=100
        )
    )

    assert data.get_filler_revenue_per_gpu_hour("H100", 8, 24) is None


async def _handled(
    context_factory, rented_data: RentedExecutorsResponse | None, **context_overrides
) -> JobResult:
    state = build_state(gpu_model_count=f"{H100}:8", rented_data=rented_data, sysbox_runtime=True)
    ctx = context_factory(
        state=state,
        tdx_attestation_passed=False,
        score=1.0,
        job_score=1.0,
        collateral_deposited=True,
        ssh_pub_keys=[],
        rented=False,
        **context_overrides,
    )
    return await ResultHandler(redis_service=None, dry_run=True).handle_result(
        context=ctx,
        miner_info=SimpleNamespace(miner_hotkey="miner-hotkey", job_batch_id="batch-1"),
        executor_info=ctx.executor,
        verified_job_info={},
        log_text="ok",
        success=True,
    )


@pytest.mark.asyncio
async def test_result_reads_the_nodes_filler_and_its_config_average(context_factory):
    executor_id = str(default_executor().uuid)
    data = RentedExecutorsResponse(
        executors={},
        all_filler_containers_by_executor={executor_id: ["filler_run-1"]},
        filler_revenue_by_gpu_config=[
            FillerRevenueByGpuConfig(
                base_model="H100", gpu_count=1, usd_per_gpu_hour=3.0, gpu_hours=100
            ),
            FillerRevenueByGpuConfig(
                base_model="H100", gpu_count=8, usd_per_gpu_hour=2.0, gpu_hours=100
            ),
        ],
    )

    result = await _handled(context_factory, data)

    assert result.has_lium_filler is True
    assert result.filler_revenue_per_gpu_hour == 2.0


@pytest.mark.asyncio
async def test_result_without_a_filler_or_backend_data(context_factory):
    no_filler = await _handled(context_factory, RentedExecutorsResponse(executors={}))
    no_data = await _handled(context_factory, None)

    for result in (no_filler, no_data):
        assert result.has_lium_filler is False
        assert result.filler_revenue_per_gpu_hour is None


def _spot_reply(**fields) -> RentedExecutorsResponse:
    # a spot node with a filler and an average: everything spot pay needs but the provider's choice
    executor_id = str(default_executor().uuid)
    return RentedExecutorsResponse.model_validate(
        {
            "executors": {},
            "spot_executor_ids": [executor_id],
            "all_filler_containers_by_executor": {executor_id: ["filler_run-1"]},
            "filler_revenue_by_gpu_config": [_GOOD_ENTRY],
            **fields,
        }
    )


_EXECUTOR_ID = str(default_executor().uuid)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields, context, expected_codes",
    [
        # demoted, force-spot, pinned and no-incentive-rental nodes all arrive this way: in the spot
        # list, not in the provider's
        ({"provider_spot_executor_ids": []}, {}, [ZeroIncentiveReason.SPOT_TIER]),
        ({"provider_spot_executor_ids": ["another-executor"]}, {}, [ZeroIncentiveReason.SPOT_TIER]),
        # an older backend that does not send the field
        ({}, {}, [ZeroIncentiveReason.SPOT_TIER]),
        # a banned provider is out even if the backend listed the node for spot pay
        (
            {"provider_spot_executor_ids": [_EXECUTOR_ID], "banned_hotkeys": ["miner-hotkey"]},
            {"is_provider_banned": True},
            [ZeroIncentiveReason.BANNED_NETWORK_ABUSE],
        ),
        (
            {"banned_hotkeys": ["miner-hotkey"]},
            {"is_provider_banned": True},
            [ZeroIncentiveReason.BANNED_NETWORK_ABUSE, ZeroIncentiveReason.SPOT_TIER],
        ),
    ],
    ids=["off-the-pay-list", "listed-for-another-node", "field-absent", "banned-listed", "banned"],
)
async def test_only_a_spot_node_on_the_pay_list_is_paid(
    context_factory, fields, context, expected_codes
):
    result = await _handled(context_factory, _spot_reply(**fields), **context)

    assert result.is_spot is True
    assert result.has_lium_filler is True
    assert result.filler_revenue_per_gpu_hour == 2.0
    _run([result, _node("secure-1")])
    assert result.incentive == 0
    assert result.spot_pay_candidate is False
    assert _codes(result) == expected_codes


@pytest.mark.asyncio
async def test_a_spot_node_on_the_pay_list_is_paid(context_factory):
    result = await _handled(
        context_factory, _spot_reply(provider_spot_executor_ids=[_EXECUTOR_ID])
    )

    assert result.is_on_spot_pay_list is True
    _run([result, _node("secure-1")])
    assert result.spot_pay_candidate is True
    # the model's fillers earned 2.0 x 100 GPU-hours over 24 h: less than 8 GPUs at 2.0 an hour
    assert result.filler_revenue_usd_per_hour == pytest.approx(2.0 * 100 / 24)
    assert result.effective_rate * result.gpu_count == pytest.approx(SPOT_FACTOR * 2.0 * 100 / 24)
    assert result.incentive > 0
    assert _codes(result) == []


@pytest.mark.asyncio
async def test_the_pay_list_alone_does_not_make_a_node_spot(context_factory):
    data = RentedExecutorsResponse(executors={}, provider_spot_executor_ids=[_EXECUTOR_ID])

    result = await _handled(context_factory, data)

    assert result.is_spot is False
    assert result.is_on_spot_pay_list is False


@pytest.mark.parametrize(
    "value, expected, warns",
    [
        (None, [], False),
        ("spot-1", [], True),
        ({"spot-1": True}, [], True),
        (["spot-1", 7, None, "spot-2"], ["spot-1", "spot-2"], False),
    ],
    ids=["null", "string", "dict", "mixed-items"],
)
def test_a_malformed_provider_spot_list_reads_as_empty(value, expected, warns, caplog):
    with caplog.at_level(logging.WARNING):
        data = RentedExecutorsResponse.model_validate(
            {**_reply([_GOOD_ENTRY]), "provider_spot_executor_ids": value}
        )

    assert data.provider_spot_executor_ids == expected
    assert data.spot_executor_ids == ["spot-1"]
    assert data.banned_hotkeys == ["banned-hk"]
    assert any("provider_spot_executor_ids is not a list" in r.message for r in caplog.records) is warns


_GOOD_ENTRY: dict = {
    "base_model": "H100",
    "gpu_count": 8,
    "usd_per_gpu_hour": 2.0,
    "gpu_hours": 100,
}


def _reply(filler_revenue_by_gpu_config) -> dict:
    return {
        "executors": {},
        "banned_hotkeys": ["banned-hk"],
        "spot_executor_ids": ["spot-1"],
        "filler_revenue_by_gpu_config": filler_revenue_by_gpu_config,
    }


def test_null_averages_read_as_none_without_a_warning(caplog):
    with caplog.at_level(logging.WARNING):
        data = RentedExecutorsResponse.model_validate(_reply(None))

    assert data.filler_revenue_by_gpu_config == []
    assert data.banned_hotkeys == ["banned-hk"]
    assert caplog.records == []


def test_invalid_average_entries_are_dropped_with_a_warning(caplog):
    malformed = [
        {"base_model": "H100", "gpu_count": 1},
        {**_GOOD_ENTRY, "usd_per_gpu_hour": "lots"},
        "8x H100",
        None,
        _GOOD_ENTRY,
    ]

    with caplog.at_level(logging.WARNING):
        data = RentedExecutorsResponse.model_validate(_reply(malformed))

    assert data.filler_revenue_by_gpu_config == [FillerRevenueByGpuConfig(**_GOOD_ENTRY)]
    assert data.get_filler_revenue_per_gpu_hour("H100", 8, 24) == 2.0
    assert data.spot_executor_ids == ["spot-1"]
    dropped = [
        r for r in caplog.records if "dropped an invalid filler_revenue_by_gpu_config" in r.message
    ]
    assert len(dropped) == 4


@pytest.mark.parametrize("value", [{"H100": 2.0}, "2.0", 2.0])
def test_a_field_that_is_not_a_list_reads_as_no_averages(value, caplog):
    with caplog.at_level(logging.WARNING):
        data = RentedExecutorsResponse.model_validate(_reply(value))

    assert data.filler_revenue_by_gpu_config == []
    assert data.banned_hotkeys == ["banned-hk"]
    assert any("is not a list" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_a_malformed_field_scores_like_an_absent_one(context_factory):
    executor_id = str(default_executor().uuid)
    fillers = {"all_filler_containers_by_executor": {executor_id: ["filler_run-1"]}}
    malformed = RentedExecutorsResponse.model_validate(
        {**_reply([{"gpu_count": "eight"}, 7]), **fillers}
    )
    absent = RentedExecutorsResponse.model_validate({"executors": {}, **fillers})

    handled = [await _handled(context_factory, data) for data in (malformed, absent)]

    assert [r.has_lium_filler for r in handled] == [True, True]
    assert [r.filler_revenue_per_gpu_hour for r in handled] == [None, None]
    new, old = [_run([result]) for result in handled]
    after, before = new.job_results["hk"][0], old.job_results["hk"][0]
    assert after.incentive == before.incentive
    assert after.effective_rate == before.effective_rate
    assert after.incentive_logs == before.incentive_logs


def test_older_backend_sends_no_averages():
    data = RentedExecutorsResponse(executors={})

    assert data.filler_revenue_by_gpu_config == []
    assert data.get_filler_revenue_per_gpu_hour("H100", 8, 24) is None
    assert data.provider_spot_executor_ids == []


def test_a_lone_one_gpu_node_has_an_average_after_two_filler_hours():
    # a lone 1x node earns from its first 2 Default Job hours, not after a full day
    data = _rented_data(
        FillerRevenueByGpuConfig(
            base_model="RTX 3090", gpu_count=1, usd_per_gpu_hour=0.08, gpu_hours=2.0
        )
    )

    floor = settings.FILLER_REVENUE_MIN_GPU_HOURS
    assert floor == 2.0
    assert data.get_filler_revenue_per_gpu_hour("RTX 3090", 1, floor) == 0.08


@pytest.mark.asyncio
@pytest.mark.parametrize("gpu_hours", [2.0, 23.9])
async def test_secure_keeps_the_24_gpu_hour_threshold_while_spot_uses_2(
    context_factory, gpu_hours
):
    # a sample of 2 to under 24 GPU-hours pays Spot, but gives a secure node no floor average
    sample = {"filler_revenue_by_gpu_config": [{**_GOOD_ENTRY, "gpu_hours": gpu_hours}]}

    secure = await _handled(context_factory, _spot_reply(spot_executor_ids=[], **sample))
    spot = await _handled(context_factory, _spot_reply(**sample))

    assert secure.is_spot is False
    assert secure.filler_revenue_per_gpu_hour is None
    # diluted by a second 8x node in its bucket, it still gets no floor top-up
    _run([secure, _node("secure-2")])
    assert secure.effective_rate == HOURLY_RATE * 0.5
    assert secure.floor_top_up_rate is None
    assert spot.is_spot is True
    assert spot.filler_revenue_per_gpu_hour == 2.0
    assert spot.filler_revenue_per_gpu_hour_at_secure_sample is None


@pytest.mark.asyncio
async def test_secure_uses_an_average_taken_over_24_gpu_hours(context_factory):
    sample = {"filler_revenue_by_gpu_config": [{**_GOOD_ENTRY, "gpu_hours": 24.0}]}

    secure = await _handled(context_factory, _spot_reply(spot_executor_ids=[], **sample))
    spot = await _handled(context_factory, _spot_reply(**sample))

    assert secure.filler_revenue_per_gpu_hour == 2.0
    # a Spot node reads it too: the floor part of its ceiling
    assert spot.filler_revenue_per_gpu_hour_at_secure_sample == 2.0
    assert secure.filler_revenue_per_gpu_hour_at_secure_sample is None


def test_the_spot_line_names_the_pay_factor_the_pool_multiplier_uses() -> None:
    # the text providers redo the sum with must say 0.9x, not 1x, of the filler earnings
    class _Result(SimpleNamespace):
        def __getattr__(self, name: str) -> None:  # the fields this test does not read
            return None

    result = _Result(executor_info=SimpleNamespace(uuid="ex-1"))
    line = MinerLogLine.spot_pay_incentive_calculated(
        hotkey="hk",
        result=result,
        secure_rate=1.0,
        filler_rate=2.0,
        paid_fraction=1.0,
        pay_factor=SPOT_FACTOR,
    )

    assert "paid more than 0.9 x what its fillers earn per hour" in line.message


# ── FLEX node pay (DAH-7649) ─────────────────────────────────────────────────
# A node with tier "flex" in executor_configs is paid idle the midpoint of its secure pay and its spot rate,
# rented a fixed share of a rented secure node's pay, whatever the spot rental setting.

FLEX_RENTAL_FACTOR = 0.75
_FLEX_CONFIG: dict = {"executor_configs": {_EXECUTOR_ID: {"tier": "flex"}}}
_ON_ALL_TIER_LISTS: dict = {"provider_spot_executor_ids": [_EXECUTOR_ID], **_FLEX_CONFIG}
def _flex(uuid: str = "flex-1", **overrides) -> JobResult:
    # a node on all three tier lists, with the pay flags the current settings resolve for it
    pay_flags: dict = rental_pay_flags(_spot_reply(**_ON_ALL_TIER_LISTS), _EXECUTOR_ID)
    return _node(uuid, **{**pay_flags, "filler_revenue_usd_per_hour": AMPLE_FILLER_EARNINGS, **overrides})


def _run_with_gpu_totals(results: list[JobResult], config: IncentiveConfig) -> None:
    # rented nodes are scored against the cycle's GPU totals and their model's share of the mining pool
    rates = scoring_rates({H100: 1.0}, tao_price=TAO_PRICE, alpha_rate=ALPHA_RATE, miner_pool_ratio=MINER_POOL_RATIO)
    cycle = {"hk": results}
    incentive = RentalPriceIncentive(
        config, rates, cycle, settle_cycle_results(cycle, {}), policy=ScoringPolicy.current()
    )
    incentive.calculate_mining_scores()


@pytest.mark.parametrize(
    "lists, algorithm, expected_flags",
    [
        (_ON_ALL_TIER_LISTS, "rental_price", (False, False, True)),
        ({**_FLEX_CONFIG, "spot_executor_ids": []}, "rental_price", (False, False, True)),
        ({"provider_spot_executor_ids": [_EXECUTOR_ID]}, "rental_price", (True, True, False)),
        ({**_ON_ALL_TIER_LISTS, "executor_configs": {_EXECUTOR_ID: {"tier": "spot"}}}, "rental_price", (True, True, False)),
        (_ON_ALL_TIER_LISTS, "default", (True, True, False)),
    ],
    ids=["flex-tier", "off-the-spot-lists", "older-backend", "spot-tier", "other-algorithm"],
)  # fmt: skip
def test_the_tier_lists_and_the_algorithm_resolve_the_pay_flags(monkeypatch, lists, algorithm, expected_flags):
    monkeypatch.setattr(settings.incentive, "algorithm", algorithm)

    pay_flags = rental_pay_flags(_spot_reply(**lists), _EXECUTOR_ID)

    resolved = tuple(pay_flags[flag] for flag in ("is_spot", "is_on_spot_pay_list", "is_flex"))
    assert resolved == expected_flags


@pytest.mark.parametrize(
    "fields, expected_tiers",
    [
        ({}, {}),
        ({"executor_configs": {"flex-1": {"tier": "flex"}, "gold-1": {"tier": "gold"}, "bare-1": {}}}, {"flex-1": "flex"}),
        ({"executor_configs": ["flex-1"]}, {}),
        ({"executor_configs": None}, {}),
    ],
    ids=["missing", "unknown-tier", "not-a-map", "null"],
)  # fmt: skip
def test_executor_configs_drop_only_what_the_validator_cannot_read(fields, expected_tiers):
    data = RentedExecutorsResponse.model_validate({**_reply([_GOOD_ENTRY]), **fields})

    assert {executor_id: config.tier for executor_id, config in data.executor_configs.items()} == expected_tiers
    assert data.spot_executor_ids == ["spot-1"]


@pytest.mark.asyncio
async def test_a_paid_flex_node_stays_spot_in_the_published_spec_and_reads_the_average_as_a_secure_node(
    context_factory
):
    thin_sample = {"filler_revenue_by_gpu_config": [{**_GOOD_ENTRY, "gpu_hours": 23.9}]}

    result = await _handled(context_factory, _spot_reply(**_ON_ALL_TIER_LISTS, **thin_sample))

    assert (result.is_flex, result.is_spot, result.spec["is_spot"]) == (True, False, True)
    assert (result.filler_revenue_per_gpu_hour, result.filler_revenue_per_gpu_hour_at_spot_sample) == (None, 2.0)


# cap 16 holds the FLEX node and its secure twin, cap 8 dilutes both to half; S = HOURLY_RATE
_FLEX_IDLE_CASES: dict[str, tuple] = {
    # id: (cap, average at the secure sample, average at the spot sample, runs a filler, secure rate, spot rate)
    "weak-filler": (16, 3.0, 3.0, True, 10.0, 2.7),
    "medium-filler": (16, 7.0, 7.0, True, 10.0, 6.3),
    "strong-filler-spot-half-at-its-secure-share": (16, 9.5, 9.5, True, 10.0, 8.0),
    "no-lium-filler": (16, 7.0, 7.0, False, 10.0, 0.0),
    # DAH-8593: the spot rate is at most 0.8 x the secure pay after the cap and the floor
    "average-at-the-spot-sample-only": (8, None, 7.0, True, 5.0, 4.0),
    "diluted-without-an-average": (8, None, None, True, 5.0, 0.0),
    "diluted-and-lifted-by-the-secure-floor": (8, 7.0, 7.0, True, 5.6, 4.48),
}


@pytest.mark.parametrize(
    "cap, secure_sample_average, spot_sample_average, has_filler, secure_rate, spot_rate",
    _FLEX_IDLE_CASES.values(),
    ids=_FLEX_IDLE_CASES.keys(),
)
def test_an_idle_flex_node_is_paid_the_midpoint_of_its_secure_twin_and_its_spot_twin_before_the_spot_pools(
    cap, secure_sample_average, spot_sample_average, has_filler, secure_rate, spot_rate
):
    flex = _flex(
        filler_revenue_per_gpu_hour=secure_sample_average,
        filler_revenue_per_gpu_hour_at_spot_sample=spot_sample_average,
        has_lium_filler=has_filler,
    )
    secure = _node("secure-1", filler_revenue_per_gpu_hour=secure_sample_average)
    spot = _spot(
        filler_revenue_per_gpu_hour=spot_sample_average,
        filler_revenue_per_gpu_hour_at_secure_sample=secure_sample_average,
        has_lium_filler=has_filler,
    )

    incentive = _run([flex, secure, spot], _config(cap))

    # the FLEX node takes a full place under the secure cap and none under the spot cap
    assert flex.unrented_cap_multiplier == secure.unrented_cap_multiplier == cap / 16
    assert (_paid_rate(secure), _paid_rate(spot)) == pytest.approx((secure_rate, spot_rate))
    assert _paid_rate(flex) == pytest.approx((secure_rate + spot_rate) / 2)
    assert min(secure_rate, spot_rate) <= _paid_rate(flex) <= max(secure_rate, spot_rate)
    inputs = flex.incentive_formula_inputs
    halves = (inputs["flex_secure_half_rate"], inputs["flex_spot_half_rate"])
    assert halves == pytest.approx((secure_rate / 2, spot_rate / 2))
    # the published keys keep their meaning: the listed rate, the bucket's pay, the floor's part alone
    assert (inputs["hourly_rate"], inputs["flex_midpoint_weight"]) == (secure.hourly_rate, 0.5)
    assert inputs["effective_rate"] == pytest.approx(0.5 * inputs["hourly_rate"] * inputs["unrented_cap_multiplier"])
    assert inputs["effective_rate"] + (inputs.get("floor_top_up_rate") or 0.0) == pytest.approx(halves[0])
    assert halves == pytest.approx(tuple(_logged(flex, RENTAL_LINE)[0][half] for half in ("flex_secure_half_rate", "flex_spot_half_rate")))
    assert "flex_secure_half_rate" not in secure.incentive_formula_inputs
    # money: the bucket budgets the part it pays, the unbucketed cost the rest, and every share is paid out
    _assert_pool_pays_exactly(incentive)
    assert _incentive_from_logged_formulas(flex) == pytest.approx(flex.incentive)
    flex_row = next(row for row in cycle_node_shares({"hk": [flex, secure, spot]}) if row["idle"] == flex.incentive)
    assert flex_row["spot"] is False and flex.incentive > 0


def test_an_idle_flex_node_is_outside_the_spot_filler_earnings_pool_and_shrinks_with_the_clamped_share():
    # the model's fillers earn too little for the spot twin's rate; the buckets take the whole burn emission
    flex = _flex(filler_revenue_per_gpu_hour_at_spot_sample=7.0, filler_revenue_usd_per_hour=8.0)
    spot = _spot(filler_revenue_per_gpu_hour=7.0, filler_revenue_usd_per_hour=8.0)

    scarce_pool = _run([flex, spot], _config(16))
    at_burn_cap = _run([_flex(filler_revenue_per_gpu_hour_at_spot_sample=7.0)], tao_price=AT_CAP_TAO_PRICE)

    assert (_paid_rate(flex), _paid_rate(spot)) == pytest.approx(((10.0 + 6.3) / 2, SPOT_FACTOR * 8.0 / 8))
    _assert_pool_pays_exactly(scarce_pool)
    [clamped] = at_burn_cap.job_results["hk"]
    assert clamped.incentive == pytest.approx(at_burn_cap.rental_share) and at_burn_cap.unbucketed_share == 0
    assert _logged(clamped, FLEX_ABOVE_BUCKET_RATE)[0]["paid_fraction"] == 0


@pytest.mark.parametrize("spot_rental_enabled", [False, True], ids=["spot-rental-off", "spot-rental-on"])
def test_a_rented_flex_node_earns_a_fixed_share_of_a_rented_secure_node_whatever_the_spot_rental_setting(
    monkeypatch, spot_rental_enabled
):
    monkeypatch.setattr(settings, "ENABLE_SPOT_RENTAL_INCENTIVE", spot_rental_enabled)
    spot, flex, secure = _spot(is_rented=True), _flex(is_rented=True), _node("secure-1", is_rented=True)

    _run_with_gpu_totals([spot, flex, secure], _config())

    assert flex.incentive == pytest.approx(FLEX_RENTAL_FACTOR * secure.incentive) and secure.incentive > 0
    assert rental_price.FLEX_RENTAL_INCENTIVE_FACTOR == FLEX_RENTAL_FACTOR
    assert spot.incentive == pytest.approx(SPOT_RENTAL_FACTOR * spot_rental_enabled * secure.incentive)
    assert _logged(flex, "Mining score is calculated")[0]["flex_rental_factor"] == FLEX_RENTAL_FACTOR


def test_a_partly_rented_split_flex_node_earns_the_rented_share_and_the_idle_midpoint_with_the_floor():
    # 4 of 8 GPUs rented in 1-GPU splits; the average at the secure sample is above the rate of the free GPUs
    split: dict = {"is_rented": True, "rented_gpu_count": 4, "supports_gpu_splitting": True, "gpu_splitting_min_count": 1}
    flex = _flex(**split, filler_revenue_per_gpu_hour=80.0, filler_revenue_per_gpu_hour_at_spot_sample=2.0)
    secure = _node("secure-1", **split)

    _run_with_gpu_totals([flex, secure], _split_config())

    assert flex.incentive_rented == pytest.approx(FLEX_RENTAL_FACTOR * secure.incentive_rented) and secure.incentive_rented > 0
    free, secure_free = (node.incentive_formula_inputs["unrented"] for node in (flex, secure))
    # DAH-8593: the free GPUs take the floor too; the secure half of a FLEX node takes half of it
    secure_half = secure_free["effective_rate"] / 2
    assert secure_half > 0 and free["flex_secure_half_rate"] == pytest.approx(FLOOR_FACTOR * 80.0 / 2)
    assert free["flex_spot_half_rate"] == pytest.approx(SPOT_FACTOR * 2.0 / 2)
    assert free["floor_top_up_rate"] == pytest.approx(FLOOR_FACTOR * 80.0 / 2 - secure_half)


def test_a_split_flex_node_moved_out_of_an_over_cap_bucket_takes_its_secure_half_with_it():
    mover = _flex(supports_gpu_splitting=True, gpu_splitting_min_count=1, filler_revenue_per_gpu_hour_at_spot_sample=2.0)
    # two stayers keep the bucket it leaves over its cap, so the two buckets weigh its rate differently
    stayers = [_node("secure-1"), _node("secure-2")]

    incentive = _run([mover, *stayers], _split_config())

    assert (mover.bucket_reassigned_from, mover.count_bucket, mover.unrented_cap_multiplier) == (8, 1, 1.0)
    assert mover.effective_rate == pytest.approx(mover.hourly_rate / 2)
    assert [_paid_rate(stayer) for stayer in stayers] == pytest.approx([HOURLY_RATE / 2] * 2)
    assert _paid_rate(mover) == pytest.approx(mover.hourly_rate / 2 + SPOT_FACTOR * 2.0 / 2)
    _assert_pool_pays_exactly(incentive)


# ── the floor the backend guarantees one node ───────────────────────────────


def test_a_guaranteed_floor_lifts_only_its_node_and_needs_no_default_job():
    guaranteed = _node("secure-1", has_lium_filler=False, idle_pay_floor_per_gpu_hour=8.0)
    other = _node("secure-2", has_lium_filler=False)

    incentive = _run([guaranteed, other])

    assert _paid_rate(guaranteed) == pytest.approx(8.0)
    assert _paid_rate(other) == pytest.approx(HOURLY_RATE * 0.5)
    [line] = _logged(guaranteed, FLOOR_APPLIED)
    assert line["floored_rate"] == 8.0
    assert "the 8 USD per GPU-hour Lium guarantees" in "".join(guaranteed.incentive_logs)
    assert _incentive_from_logged_formulas(guaranteed) == pytest.approx(guaranteed.incentive)
    _assert_pool_pays_exactly(incentive)


def test_a_guaranteed_floor_and_the_filler_floor_pay_the_higher_one_once():
    low, high = (_node(f"secure-{r}", filler_revenue_per_gpu_hour=8.0, idle_pay_floor_per_gpu_hour=r) for r in (1.0, 9.0))

    incentive = _run([low, high])

    assert [_paid_rate(low), _paid_rate(high)] == pytest.approx([FLOOR_FACTOR * 8.0, 9.0])
    _assert_pool_pays_exactly(incentive)


def test_a_guaranteed_floor_pays_nothing_on_a_rented_or_excluded_node():
    rented = _node("secure-1", is_rented=True, idle_pay_floor_per_gpu_hour=8.0)
    paused = _node("secure-2", is_new_rentals_paused=True, idle_pay_floor_per_gpu_hour=8.0)

    incentive = _run([rented, paused])

    assert incentive._unbucketed_rental_cost == 0
    assert paused.incentive == 0


def test_a_malformed_guaranteed_floor_is_dropped_and_never_fails_the_reply():
    floors = {"node-1": 4.8, "node-2": "x", "node-3": -1, "node-4": None, "node-5": True, "node-6": 10**400}

    replies = [
        RentedExecutorsResponse.model_validate({"executors": {}, "idle_pay_floor_by_executor": value})
        for value in (floors, None)
    ]

    assert [reply.idle_pay_floor_by_executor for reply in replies] == [{"node-1": 4.8}, {}]


@pytest.mark.asyncio
@pytest.mark.parametrize("owner, floor", [("miner-hotkey", 8.0), ("another-miner", None)])
async def test_a_guaranteed_floor_is_only_for_the_miner_the_node_is_listed_under(context_factory, owner, floor):
    data = RentedExecutorsResponse(
        executors={}, idle_pay_floor_by_executor={_EXECUTOR_ID: 8.0}, executor_owner_hotkeys={_EXECUTOR_ID: owner}
    )

    assert (await _handled(context_factory, data)).idle_pay_floor_per_gpu_hour == floor


def test_a_guaranteed_floor_adds_nothing_to_the_free_gpus_of_a_partly_rented_node():
    split = _node(
        "split-1", is_rented=True, rented_gpu_count=4, supports_gpu_splitting=True, gpu_splitting_min_count=1,
        idle_pay_floor_per_gpu_hour=1.2 * HOURLY_RATE,
    )

    incentive = _run([split], _split_config())

    assert split.incentive_formula_inputs["unrented"]["effective_rate"] > 0
    assert incentive._unbucketed_rental_cost == 0
