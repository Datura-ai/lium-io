"""DAH-2251 (spec pivot) — burn-sourced referral emission pool.

``DefaultIncentive.apply_referral_pool`` redirects a configurable share of the
cycle's total emission from the RESIDUAL BURN pool to miners who referred paying
customers, split by each referrer's EMA (read from ``ReferralFeedClient``, fail
closed). These tests prove the invariants that make the mechanism safe:

- Miners (non-referrer, non-burner) are never diluted.
- The cycle total is conserved — value only moves burn -> referrers.
- The pool is ``min(share * total, burn_total)`` — rental-share/miners keep first
  claim because the pool can never draw more than the residual burn.
- The mechanism fails closed: an empty feed, a zero/negative/NaN share, or an
  ineligible referrer (not in this cycle's miners, non-positive EMA, or a burn
  hotkey) all leave scores exactly as the no-referral baseline.
"""

import logging
import math

import pytest
from constants import TOTAL_BURN_EMISSION
from incentive.config import IncentiveConfig
from incentive.default import DefaultIncentive
from incentive.policy import ScoringPolicy
from tests.helpers import scoring_rates

pytest_plugins = ["fixtures.incentive_fixtures"]

# Single burn wallet — NEW_BURNERS all point at one UID, so it absorbs the whole
# burn_share and gives every test a burn hotkey with a known, non-zero score.
BURN_UID = 47
BURN_HOTKEY = "hk_burn"


def _incentive_with_referral_share(share: float, weights: dict[str, float]) -> DefaultIncentive:
    policy = ScoringPolicy.current().model_copy(
        update={"burner_slots": (BURN_UID,), "burner_coldkeys": {}, "referral_emission_share": share}
    )
    return DefaultIncentive(IncentiveConfig(), scoring_rates(referral_weights=weights), {}, {}, policy=policy)


@pytest.fixture
def miners(create_neuron_info):
    """Burn wallet plus two regular (non-referrer) miners and two referrers."""
    return [
        create_neuron_info(uid=BURN_UID, hotkey=BURN_HOTKEY),
        create_neuron_info(uid=2, hotkey="miner_a"),
        create_neuron_info(uid=3, hotkey="miner_b"),
        create_neuron_info(uid=4, hotkey="referrer_1"),
        create_neuron_info(uid=5, hotkey="referrer_2"),
    ]


def test_miners_never_diluted_empty_vs_nonempty_feed(miners):
    """A non-referrer, non-burner miner's score is identical whether the referral feed
    is empty or populated — the pool only ever moves value between burn and referrers."""
    empty = _incentive_with_referral_share(0.2, {})
    populated = _incentive_with_referral_share(0.2, {"referrer_1": 3.0, "referrer_2": 1.0})
    empty.miner_incentives = {"miner_a": 0.08, "miner_b": 0.05}
    populated.miner_incentives = empty.miner_incentives.copy()

    baseline = empty.calculate_final_weights(miners)
    with_referrals = populated.calculate_final_weights(miners)

    assert with_referrals["miner_a"] == pytest.approx(baseline["miner_a"])
    assert with_referrals["miner_b"] == pytest.approx(baseline["miner_b"])
    # Sanity: the referral step actually did something (burn moved, referrers gained).
    assert with_referrals[BURN_HOTKEY] < baseline[BURN_HOTKEY]
    assert with_referrals["referrer_1"] > 0
    assert with_referrals["referrer_2"] > 0


def test_total_score_conserved(miners):
    """The referral step only redistributes value — the grand total is unchanged."""
    incentive = _incentive_with_referral_share(0.15, {"referrer_1": 2.0, "referrer_2": 1.0})
    incentive.miner_incentives = {"miner_a": 0.08, "miner_b": 0.05}

    total_before = TOTAL_BURN_EMISSION + 0.08 + 0.05
    scores = incentive.calculate_final_weights(miners)

    assert sum(scores.values()) == pytest.approx(total_before)


def test_pool_equals_min_share_total_and_gains_losses_match(miners):
    """Pool = min(share*total, burn_total); referrers' summed gain and burn's summed
    loss both equal the pool (within 1e-9)."""
    incentive = _incentive_with_referral_share(0.1, {"referrer_1": 3.0, "referrer_2": 1.0})
    incentive.miner_incentives = {"miner_a": 0.08, "miner_b": 0.05}

    total_before = TOTAL_BURN_EMISSION + 0.08 + 0.05
    burn_total_before = TOTAL_BURN_EMISSION
    expected_pool = min(0.1 * total_before, burn_total_before)
    assert expected_pool < burn_total_before  # sanity: this case is NOT capped

    scores = incentive.calculate_final_weights(miners)

    burn_loss = burn_total_before - scores[BURN_HOTKEY]
    referrer_gain = scores["referrer_1"] + scores["referrer_2"]

    assert burn_loss == pytest.approx(expected_pool, abs=1e-9)
    assert referrer_gain == pytest.approx(expected_pool, abs=1e-9)
    # EMA-proportional split: referrer_1 (EMA 3.0) gets 3x referrer_2 (EMA 1.0).
    assert scores["referrer_1"] == pytest.approx(3 * scores["referrer_2"])


def test_pool_capped_at_burn_total_miners_still_untouched(miners):
    """Rental-share-first / cap: when share*total > burn_total, the pool is capped at
    burn_total — burn is fully (not over-)drained, and miners remain untouched."""
    incentive = _incentive_with_referral_share(0.99, {"referrer_1": 1.0})
    incentive.miner_incentives = {"miner_a": 0.08, "miner_b": 0.05}

    total_before = TOTAL_BURN_EMISSION + 0.08 + 0.05
    assert 0.99 * total_before > TOTAL_BURN_EMISSION  # sanity: this case IS capped

    scores = incentive.calculate_final_weights(miners)

    assert scores[BURN_HOTKEY] == pytest.approx(0.0, abs=1e-9)
    assert scores["referrer_1"] == pytest.approx(TOTAL_BURN_EMISSION)
    assert scores["miner_a"] == pytest.approx(0.08)
    assert scores["miner_b"] == pytest.approx(0.05)


def test_fail_closed_empty_feed(miners):
    """An empty referral feed leaves cycle_scores equal to the no-referral baseline."""
    incentive = _incentive_with_referral_share(0.2, {})
    incentive.miner_incentives = {"miner_a": 0.08, "miner_b": 0.05}

    scores = incentive.calculate_final_weights(miners)

    assert scores["miner_a"] == pytest.approx(0.08)
    assert scores["miner_b"] == pytest.approx(0.05)
    assert scores[BURN_HOTKEY] == pytest.approx(TOTAL_BURN_EMISSION)
    # referrer_1/2 are registered miners with no mining/rental incentive of their own,
    # so they're present (via the base fill-in loop) but exactly zero — not enriched.
    assert scores["referrer_1"] == pytest.approx(0.0)
    assert scores["referrer_2"] == pytest.approx(0.0)


@pytest.mark.parametrize("share", [0.0, -0.5, math.nan])
def test_fail_closed_non_positive_or_nan_share(miners, share):
    """A zero, negative, or NaN REFERRAL_EMISSION_SHARE is a no-op, even with a
    populated feed — the default (0.0) keeps the feature inert."""
    incentive = _incentive_with_referral_share(share, {"referrer_1": 3.0, "referrer_2": 1.0})
    incentive.miner_incentives = {"miner_a": 0.08, "miner_b": 0.05}

    scores = incentive.calculate_final_weights(miners)

    assert scores["miner_a"] == pytest.approx(0.08)
    assert scores["miner_b"] == pytest.approx(0.05)
    assert scores[BURN_HOTKEY] == pytest.approx(TOTAL_BURN_EMISSION)
    assert scores["referrer_1"] == pytest.approx(0.0)
    assert scores["referrer_2"] == pytest.approx(0.0)


def test_eligibility_filters_drop_ineligible_referrers(miners, caplog):
    """A feed hotkey not in this cycle's miners, with non-positive EMA, or that is a
    burn hotkey contributes nothing to the pool — verified directly on
    ``apply_referral_pool`` with a hand-built feed exercising all three cases."""
    incentive = _incentive_with_referral_share(
        0.5,
        {
            "not_a_miner_this_cycle": 5.0,  # not in `miners` -> ineligible
            "referrer_1": 0.0,  # non-positive EMA -> ineligible
            "referrer_2": -1.0,  # negative EMA -> ineligible
            BURN_HOTKEY: 10.0,  # a burn hotkey -> ineligible even with EMA
        }
    )

    burn_scores = {BURN_HOTKEY: TOTAL_BURN_EMISSION}
    cycle_scores = dict(burn_scores)
    cycle_scores["miner_a"] = 0.08
    cycle_scores["miner_b"] = 0.05

    before = dict(cycle_scores)
    with caplog.at_level(logging.WARNING):
        incentive.apply_referral_pool(cycle_scores, burn_scores, miners, incentive.rates.referral_weights)

    # No eligible referrer -> total_ema <= 0 -> the whole step is a no-op.
    assert cycle_scores == before
    # ...but not a SILENT one: the feed named 4 referrers and every one was dropped, which
    # is a backend/validator disagreement an operator needs to see.
    assert "no eligible referrer" in caplog.text


def test_eligibility_filters_only_eligible_referrer_gets_pool(miners):
    """When the feed mixes eligible and ineligible hotkeys, only the eligible one
    (registered this cycle, positive EMA, not a burn hotkey) receives the pool."""
    incentive = _incentive_with_referral_share(
        0.1,
        {
            "referrer_1": 2.0,  # eligible
            "not_a_miner_this_cycle": 100.0,  # ineligible: absent from `miners`
            "referrer_2": 0.0,  # ineligible: zero EMA
            BURN_HOTKEY: 50.0,  # ineligible: burn hotkey
        }
    )

    burn_scores = {BURN_HOTKEY: TOTAL_BURN_EMISSION}
    cycle_scores = dict(burn_scores)
    cycle_scores["miner_a"] = 0.08
    cycle_scores["miner_b"] = 0.05
    total_before = sum(cycle_scores.values())

    incentive.apply_referral_pool(cycle_scores, burn_scores, miners, incentive.rates.referral_weights)

    expected_pool = min(0.1 * total_before, TOTAL_BURN_EMISSION)
    assert cycle_scores["referrer_1"] == pytest.approx(expected_pool, abs=1e-9)
    assert "referrer_2" not in cycle_scores
    assert "not_a_miner_this_cycle" not in cycle_scores
    assert cycle_scores["miner_a"] == pytest.approx(0.08)
    assert cycle_scores["miner_b"] == pytest.approx(0.05)
    assert cycle_scores[BURN_HOTKEY] == pytest.approx(TOTAL_BURN_EMISSION - expected_pool, abs=1e-9)


def test_no_op_when_burn_total_is_zero(miners):
    """No residual burn to draw from -> the referral step is a no-op even with a
    positive share and eligible referrers (miners are never touched, and there is
    nothing to redirect since the pool is capped at burn_total == 0)."""
    incentive = _incentive_with_referral_share(0.5, {"referrer_1": 2.0})

    burn_scores: dict[str, float] = {}
    cycle_scores = {"miner_a": 0.08, "miner_b": 0.05}
    before = dict(cycle_scores)
    incentive.apply_referral_pool(cycle_scores, burn_scores, miners, incentive.rates.referral_weights)

    assert cycle_scores == before
    assert "referrer_1" not in cycle_scores
