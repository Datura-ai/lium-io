"""The A100 and L40S 8-card buckets use a lower idle cap than the default 8-card bucket.

These tests replay the production `IncentiveConfig` defaults: a fill above the cap is
diluted by the cap multiplier from settings, a fill under it is paid in full, and the 1×
buckets and the other families are untouched. With either cap back at the default the
dilution assertions fail.
"""


import pytest
from incentive.config import BASE_GPU_MAP, MAX_UNRENTED_GPUS_BY_TYPE, RENTAL_PRICES_PER_HOUR, IncentiveConfig
from incentive.policy import ScoringPolicy
from incentive.rental_price import RentalPriceIncentive
from tests.helpers import scoring_rates
from services.task import JobResult

from tests.test_rental_price_incentive_flow import _make_pcc_job, _total_gpu_counts

A100 = "NVIDIA A100-SXM4-80GB"
L40S = "NVIDIA L40S"
V100 = "NVIDIA Tesla V100 Tensor Core GPU"
RTX_5090 = "NVIDIA GeForce RTX 5090"
NO_IDLE_PAY_BASE_MODELS = {"V100"}  # DAH-5611


def _run_with_production_config(
    job_results: dict[str, list[JobResult]],
) -> RentalPriceIncentive:
    incentive = RentalPriceIncentive(
        IncentiveConfig(),
        scoring_rates({row.gpu_model: 0.3 for rows in job_results.values() for row in rows}),
        job_results,
        policy=ScoringPolicy.current(),
        total_gpu_model_count_map=_total_gpu_counts(job_results),
    )
    incentive.calculate_mining_scores()
    return incentive


def test_idle_8_card_a100_nodes_over_the_cap_share_the_capped_pay():
    """Six idle 8-card A100 nodes exceed the bucket cap and are diluted by the cap multiplier."""
    jobs = {f"miner_{i}": [_make_pcc_job(f"a100-8x-{i}", A100, 8)] for i in range(6)}
    jobs["miner_1x"] = [_make_pcc_job("a100-1x", A100, 1)]

    incentive = _run_with_production_config(jobs)

    assert incentive.unrented_count_by_bucket[("A100", 8)] == 48
    assert incentive.cap_multiplier_by_bucket[("A100", 8)] == pytest.approx(32 / 48)
    for i in range(6):
        result = jobs[f"miner_{i}"][0]
        assert result.count_bucket == 8
        assert result.max_cap == 32
        assert result.cap_dilution_applied is True
        assert result.effective_rate == pytest.approx(result.hourly_rate * 32 / 48)

    single = jobs["miner_1x"][0]
    assert single.count_bucket == 1
    assert single.max_cap == 10
    assert single.cap_dilution_applied is False
    assert single.unrented_cap_multiplier == pytest.approx(1.0)


def test_one_idle_node_per_family_is_paid_in_full():
    """One idle 8-card node per family sits under the cap, so it is paid in full."""
    jobs = {
        "miner_a100": [_make_pcc_job("a100-8x-0", A100, 8)],
        "miner_l40s": [_make_pcc_job("l40s-8x-0", L40S, 8)],
    }

    incentive = _run_with_production_config(jobs)

    for key in (("A100", 8), ("L40S", 8)):
        assert incentive.unrented_count_by_bucket[key] == 8
        assert incentive.cap_multiplier_by_bucket[key] == pytest.approx(1.0)
    for jobs_of_miner in jobs.values():
        assert jobs_of_miner[0].cap_dilution_applied is False
        assert jobs_of_miner[0].effective_rate == pytest.approx(jobs_of_miner[0].hourly_rate)


def test_every_gpu_model_has_a_positive_idle_cap_and_a_rate():
    """Regression: a model whose base model had an empty cap earned nothing while free (DAH-5070, Fish 23 Oct)."""
    for gpu_model, base_model in BASE_GPU_MAP.items():
        if base_model in NO_IDLE_PAY_BASE_MODELS:
            assert MAX_UNRENTED_GPUS_BY_TYPE[base_model] == {}, gpu_model
            continue
        assert MAX_UNRENTED_GPUS_BY_TYPE.get(base_model), gpu_model
        assert all(cap > 0 for cap in MAX_UNRENTED_GPUS_BY_TYPE[base_model].values()), gpu_model
        assert RENTAL_PRICES_PER_HOUR.get(gpu_model, 0) > 0, gpu_model


def test_idle_v100_earns_no_idle_pay():
    """V100 nodes sat idle with no renters, so they are out of the idle program (DAH-5611)."""
    jobs = {"miner_v100": [_make_pcc_job("v100-8x", V100, 8)]}

    incentive = _run_with_production_config(jobs)

    result = jobs["miner_v100"][0]
    assert "V100" not in incentive.config.rental_incentive_gpu_types
    assert result.eligible_for_rental_share is False
    assert result.mining_score == 0


H200 = "NVIDIA H200"


B300 = "NVIDIA B300 SXM6 AC"
B200 = "NVIDIA B200"


@pytest.mark.parametrize("base_model", ["B300", "B200", "H200"])
def test_b300_b200_h200_idle_caps_are_two_cards_and_two_chassis(base_model: str):
    """Two single cards and two full 8-card chassis (Rustam, 11 Dec 2026)."""
    assert MAX_UNRENTED_GPUS_BY_TYPE[base_model] == {1: 2, 8: 16}
    assert IncentiveConfig().max_unrented_gpus[base_model] == {1: 2, 8: 16}


@pytest.mark.parametrize(("gpu_model", "base_model"), [(B300, "B300"), (B200, "B200"), (H200, "H200")])
def test_three_idle_nodes_per_bucket_share_the_pay_of_two_slots(gpu_model: str, base_model: str):
    """Three idle 8-card nodes share the pay of two chassis and three idle single cards the pay of two cards."""
    jobs = {f"miner_8x_{i}": [_make_pcc_job(f"node-8x-{i}", gpu_model, 8)] for i in range(3)}
    jobs.update({f"miner_1x_{i}": [_make_pcc_job(f"node-1x-{i}", gpu_model, 1)] for i in range(3)})

    incentive = _run_with_production_config(jobs)

    assert incentive.cap_multiplier_by_bucket[(base_model, 8)] == pytest.approx(16 / 24)
    assert incentive.cap_multiplier_by_bucket[(base_model, 1)] == pytest.approx(2 / 3)
    for i in range(3):
        chassis = jobs[f"miner_8x_{i}"][0]
        assert chassis.max_cap == 16
        assert chassis.effective_rate == pytest.approx(chassis.hourly_rate * 16 / 24)
        single = jobs[f"miner_1x_{i}"][0]
        assert single.max_cap == 2
        assert single.effective_rate == pytest.approx(single.hourly_rate * 2 / 3)


def test_idle_h200_nodes_over_the_caps_share_the_capped_pay():
    """Five idle 8-card and six idle 1-card H200 nodes exceed the caps; a rented H200 stays out of the idle pool."""
    jobs = {f"miner_8x_{i}": [_make_pcc_job(f"h200-8x-{i}", H200, 8)] for i in range(5)}
    jobs.update({f"miner_1x_{i}": [_make_pcc_job(f"h200-1x-{i}", H200, 1)] for i in range(6)})
    jobs["miner_rented"] = [_make_pcc_job("h200-8x-rented", H200, 8, is_rented=True)]

    incentive = _run_with_production_config(jobs)

    assert incentive.unrented_count_by_bucket[("H200", 8)] == 40
    assert incentive.cap_multiplier_by_bucket[("H200", 8)] == pytest.approx(16 / 40)
    assert incentive.unrented_count_by_bucket[("H200", 1)] == 6
    assert incentive.cap_multiplier_by_bucket[("H200", 1)] == pytest.approx(2 / 6)
    for i in range(5):
        result = jobs[f"miner_8x_{i}"][0]
        assert result.max_cap == 16
        assert result.cap_dilution_applied is True
        assert result.effective_rate == pytest.approx(result.hourly_rate * 16 / 40)
    for i in range(6):
        result = jobs[f"miner_1x_{i}"][0]
        assert result.max_cap == 2
        assert result.effective_rate == pytest.approx(result.hourly_rate * 2 / 6)

    rented = jobs["miner_rented"][0]
    assert rented.eligible_for_rental_share is False
    assert rented.unrented_cap_multiplier is None


def test_idle_h200_spot_nodes_over_the_cap_share_the_capped_spot_pay():
    """Five idle 8-card Spot H200 nodes exceed the cap in their own Spot pool."""
    jobs = {}
    for i in range(5):
        job = _make_pcc_job(f"h200-spot-8x-{i}", H200, 8)
        job.is_spot = True
        job.is_on_spot_pay_list = True
        job.has_lium_filler = True
        job.filler_revenue_per_gpu_hour = 10.0
        jobs[f"miner_spot_{i}"] = [job]

    incentive = _run_with_production_config(jobs)

    assert incentive.spot_count_by_bucket[("H200", 8)] == 40
    for i in range(5):
        result = jobs[f"miner_spot_{i}"][0]
        assert result.spot_cap == 16
        assert result.spot_cap_multiplier == pytest.approx(16 / 40)


RTX_6000_ADA = "NVIDIA RTX 6000 Ada Generation"


def test_rtx_6000_ada_single_card_idle_cap_is_five():
    """Five single cards and four full 8-card chassis (DAH-7495)."""
    assert MAX_UNRENTED_GPUS_BY_TYPE["RTX 6000 Ada Generation"] == {1: 5, 8: 32}
    assert IncentiveConfig().max_unrented_gpus["RTX 6000 Ada Generation"] == {1: 5, 8: 32}


def test_idle_single_rtx_6000_ada_nodes_over_the_cap_share_five_slots():
    """Seven idle 1-card nodes share the pay of five slots; two idle 8-card nodes are paid in full."""
    jobs = {f"miner_1x_{i}": [_make_pcc_job(f"ada-1x-{i}", RTX_6000_ADA, 1)] for i in range(7)}
    jobs.update({f"miner_8x_{i}": [_make_pcc_job(f"ada-8x-{i}", RTX_6000_ADA, 8)] for i in range(2)})

    incentive = _run_with_production_config(jobs)

    assert incentive.unrented_count_by_bucket[("RTX 6000 Ada Generation", 1)] == 7
    assert incentive.cap_multiplier_by_bucket[("RTX 6000 Ada Generation", 1)] == pytest.approx(5 / 7)
    assert incentive.cap_multiplier_by_bucket[("RTX 6000 Ada Generation", 8)] == 1.0
    for i in range(7):
        assert jobs[f"miner_1x_{i}"][0].unrented_cap_multiplier == pytest.approx(5 / 7)
    for i in range(2):
        assert jobs[f"miner_8x_{i}"][0].unrented_cap_multiplier == 1.0


CMP_170HX = "NVIDIA CMP 170HX"
H100 = "NVIDIA H100 80GB HBM3"
H200_NVL = "NVIDIA H200 NVL"
RTX_PRO_6000_SERVER = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
RTX_PRO_6000_WORKSTATION = "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
RTX_PRO_6000_MAX_Q = "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"
RTX_PRO_5000 = "NVIDIA RTX PRO 5000 Blackwell"
RTX_3090 = "NVIDIA GeForce RTX 3090"
GB10 = "NVIDIA GB10"
GB300 = "NVIDIA GB300"
GB200 = "NVIDIA GB200"


@pytest.mark.parametrize(
    ("gpu_model", "base_model"),
    [
        (RTX_6000_ADA, "RTX 6000 Ada Generation"),
        (A100, "A100"),
        (H100, "H100"),
        (RTX_PRO_6000_SERVER, "RTX PRO 6000"),
    ],
)
def test_five_idle_8_card_nodes_share_the_pay_of_four_chassis(gpu_model: str, base_model: str):
    """The 8× bucket of these families pays four chassis (DAH-7495; H100 and RTX PRO 6000 since 7 Dec 2026);
    a fifth idle node dilutes all five."""
    jobs = {f"miner_{i}": [_make_pcc_job(f"node-8x-{i}", gpu_model, 8)] for i in range(5)}

    incentive = _run_with_production_config(jobs)

    assert MAX_UNRENTED_GPUS_BY_TYPE[base_model][8] == 32
    assert incentive.unrented_count_by_bucket[(base_model, 8)] == 40
    assert incentive.cap_multiplier_by_bucket[(base_model, 8)] == pytest.approx(32 / 40)
    for i in range(5):
        result = jobs[f"miner_{i}"][0]
        assert result.max_cap == 32
        assert result.effective_rate == pytest.approx(result.hourly_rate * 32 / 40)


def test_idle_cmp_170hx_nodes_share_one_slot_per_bucket():
    """CMP 170HX pays one 8-card chassis and one single card (DAH-7495); more idle nodes share that pay."""
    jobs = {f"miner_8x_{i}": [_make_pcc_job(f"cmp-8x-{i}", CMP_170HX, 8)] for i in range(2)}
    jobs.update({f"miner_1x_{i}": [_make_pcc_job(f"cmp-1x-{i}", CMP_170HX, 1)] for i in range(3)})

    incentive = _run_with_production_config(jobs)

    assert MAX_UNRENTED_GPUS_BY_TYPE["CMP 170HX"] == {1: 1, 8: 8}
    assert incentive.cap_multiplier_by_bucket[("CMP 170HX", 8)] == pytest.approx(8 / 16)
    assert incentive.cap_multiplier_by_bucket[("CMP 170HX", 1)] == pytest.approx(1 / 3)
    for i in range(2):
        result = jobs[f"miner_8x_{i}"][0]
        assert result.effective_rate == pytest.approx(result.hourly_rate / 2)
    for i in range(3):
        result = jobs[f"miner_1x_{i}"][0]
        assert result.effective_rate == pytest.approx(result.hourly_rate / 3)


def test_rtx_pro_5000_idle_caps_are_five_single_cards_and_four_chassis():
    """The single-card bucket pays for 5 cards (DAH-7567); the 8-card bucket pays four chassis
    (Rustam, 15 Dec 2026)."""
    assert MAX_UNRENTED_GPUS_BY_TYPE["RTX PRO 5000"] == {1: 5, 8: 32}
    assert IncentiveConfig().max_unrented_gpus["RTX PRO 5000"] == {1: 5, 8: 32}


@pytest.mark.parametrize("gpu_count", [1, 8])
def test_idle_rtx_pro_5000_node_is_rated_at_forty_seven_cents(gpu_count: int):
    """An idle RTX PRO 5000 node of each size is rated at $0.47 per GPU-hour (Rustam, 15 Dec 2026)."""
    assert IncentiveConfig().rental_prices_per_hour[RTX_PRO_5000] == 0.47
    jobs = {"miner": [_make_pcc_job("rtx-pro-5000", RTX_PRO_5000, gpu_count)]}

    _run_with_production_config(jobs)

    assert jobs["miner"][0].hourly_rate == pytest.approx(0.47)
    assert jobs["miner"][0].effective_rate == pytest.approx(0.47)


@pytest.mark.parametrize("gpu_model", [RTX_PRO_6000_SERVER, RTX_PRO_6000_WORKSTATION, RTX_PRO_6000_MAX_Q])
@pytest.mark.parametrize("gpu_count", [1, 8])
def test_idle_rtx_pro_6000_node_is_rated_at_seventy_cents(gpu_model: str, gpu_count: int):
    """An idle RTX PRO 6000 node of each edition and size is rated at $0.70 per GPU-hour (Rustam, 15 Dec 2026)."""
    assert IncentiveConfig().rental_prices_per_hour[gpu_model] == 0.70
    jobs = {"miner": [_make_pcc_job("rtx-pro-6000", gpu_model, gpu_count)]}

    _run_with_production_config(jobs)

    assert jobs["miner"][0].hourly_rate == pytest.approx(0.70)
    assert jobs["miner"][0].effective_rate == pytest.approx(0.70)


@pytest.mark.parametrize("gpu_count", [1, 8])
def test_idle_rtx_5090_node_is_rated_at_forty_cents(gpu_count: int):
    """DAH-7567: an idle RTX 5090 node of each size is rated at $0.40 per GPU-hour."""
    assert IncentiveConfig().rental_prices_per_hour[RTX_5090] == 0.40
    jobs = {"miner": [_make_pcc_job("rtx-5090", RTX_5090, gpu_count)]}

    _run_with_production_config(jobs)

    assert jobs["miner"][0].hourly_rate == pytest.approx(0.40)


@pytest.mark.parametrize("gpu_count", [1, 8])
def test_idle_rtx_3090_node_is_rated_at_thirteen_cents(gpu_count: int):
    """An idle RTX 3090 node of each size is rated at $0.13 per GPU-hour (Rustam, 24 Dec 2026)."""
    assert IncentiveConfig().rental_prices_per_hour[RTX_3090] == 0.13
    jobs = {"miner": [_make_pcc_job("rtx-3090", RTX_3090, gpu_count)]}

    _run_with_production_config(jobs)

    assert jobs["miner"][0].hourly_rate == pytest.approx(0.13)
    assert jobs["miner"][0].effective_rate == pytest.approx(0.13)


def test_ten_idle_gb10_nodes_share_the_pay_of_five():
    """GB10 pays five single cards and two full 8-card chassis (Rustam, 24 Dec 2026)."""
    assert IncentiveConfig().max_unrented_gpus["GB10"] == {1: 5, 8: 16}
    jobs = {f"miner_{i}": [_make_pcc_job(f"gb10-{i}", GB10, 1)] for i in range(10)}

    _run_with_production_config(jobs)

    for miner_jobs in jobs.values():
        assert miner_jobs[0].hourly_rate == pytest.approx(0.20)
        assert miner_jobs[0].effective_rate == pytest.approx(0.10)


@pytest.mark.parametrize("base_model", ["GTX 1660 SUPER", "GTX 1660 Ti"])
def test_gtx_1660_super_and_ti_idle_caps_are_ten_single_cards_and_two_chassis(base_model: str):
    """The 8-card bucket pays two full chassis (Rustam, 24 Dec 2026); the single-card bucket keeps the default."""
    assert MAX_UNRENTED_GPUS_BY_TYPE[base_model] == {1: 10, 8: 16}
    assert IncentiveConfig().max_unrented_gpus[base_model] == {1: 10, 8: 16}


@pytest.mark.parametrize("base_model", ["H100", "RTX PRO 6000"])
def test_h100_and_rtx_pro_6000_idle_caps_are_halved(base_model: str):
    """Five single cards and four full 8-card chassis (Rustam, 7 Dec 2026)."""
    assert MAX_UNRENTED_GPUS_BY_TYPE[base_model] == {1: 5, 8: 32}
    assert IncentiveConfig().max_unrented_gpus[base_model] == {1: 5, 8: 32}


@pytest.mark.parametrize("gpu_model", [H200, H200_NVL])
@pytest.mark.parametrize("gpu_count", [1, 8])
def test_idle_h200_node_is_rated_at_two_dollars(gpu_model: str, gpu_count: int):
    """An idle H200 or H200 NVL node of each size is rated at $2.00 per GPU-hour (Rustam, 7 Dec 2026)."""
    assert IncentiveConfig().rental_prices_per_hour[gpu_model] == 2.0
    jobs = {"miner": [_make_pcc_job("h200", gpu_model, gpu_count)]}

    _run_with_production_config(jobs)

    assert jobs["miner"][0].hourly_rate == pytest.approx(2.0)
    assert jobs["miner"][0].effective_rate == pytest.approx(2.0)


@pytest.mark.parametrize(("gpu_model", "base_model"), [(GB300, "GB300"), (GB200, "GB200")])
def test_idle_grace_blackwell_nodes_share_one_slot_per_bucket_at_a_dollar_fifty(gpu_model: str, base_model: str):
    """GB300 and GB200 pay one 8-card chassis and one single card at $1.50 per GPU-hour (Rustam, 7 Dec 2026)."""
    jobs = {f"miner_8x_{i}": [_make_pcc_job(f"gb-8x-{i}", gpu_model, 8)] for i in range(2)}
    jobs.update({f"miner_1x_{i}": [_make_pcc_job(f"gb-1x-{i}", gpu_model, 1)] for i in range(3)})

    incentive = _run_with_production_config(jobs)

    assert MAX_UNRENTED_GPUS_BY_TYPE[base_model] == {1: 1, 8: 8}
    assert incentive.cap_multiplier_by_bucket[(base_model, 8)] == pytest.approx(8 / 16)
    assert incentive.cap_multiplier_by_bucket[(base_model, 1)] == pytest.approx(1 / 3)
    for i in range(2):
        result = jobs[f"miner_8x_{i}"][0]
        assert result.hourly_rate == pytest.approx(1.5)
        assert result.effective_rate == pytest.approx(1.5 / 2)
    for i in range(3):
        result = jobs[f"miner_1x_{i}"][0]
        assert result.hourly_rate == pytest.approx(1.5)
        assert result.effective_rate == pytest.approx(1.5 / 3)
