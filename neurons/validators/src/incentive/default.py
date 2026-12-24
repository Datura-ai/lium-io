"""Default incentive algorithm implementation.

This implementation extracts the original score calculation and weight distribution
logic to maintain backward compatibility with the existing system.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from core.log_message import _m, get_extra_info
from core.nvidia_driver import DriverPolicy, driver_below_minimum, driver_below_network_minimum
from incentive.base import BaseIncentive
from incentive.miner_incentive_log import MinerLogLine, ZeroIncentiveReason
from services.task.messages import (
    ExecutorImageMessages,
    FinalizeMessages,
    TenantEnforcementMessages,
)
from services.task.models import JobResult

if TYPE_CHECKING:
    import bittensor

    from incentive.scoring import ScoringMiner

logger = logging.getLogger(__name__)


# The ways a run ends with score 0 and the OUTDATED report attached instead of failing at the
# image check: a rented executor's image check passes and the tenant-enforcement halt ends the run
# (RENTED); a run that reaches finalize ends on VALIDATION_COMPLETED.
RUN_ENDED_WITHOUT_FAILING = frozenset(
    {
        FinalizeMessages.COMPLETED.reason,
        TenantEnforcementMessages.ALREADY_RENTED.reason,
    }
)


def get_min_driver_multiplier(
    driver_version: str,
    is_rented: bool = False,
    is_split_remainder: bool = False,
    policy: DriverPolicy | None = None,
) -> float:
    """Minimum NVIDIA driver multiplier.

    An executor whose reported driver is at least ``settings.MIN_NVIDIA_DRIVER_VERSION``
    (compared as a dotted version tuple) is unaffected (multiplier 1.0). A non-compliant
    unrented executor is fully gated (multiplier 0.0).

    Currently-rented executors are always exempt — an active customer must not be
    penalised because their miner has not yet upgraded the host driver. The free remainder of a
    partly rented split node is exempt from the branch floors only (its host cannot upgrade under
    the rental); the network minimum, which it was already held to, still applies.

    A missing or unparseable ``driver_version`` means the value was not reported (a real
    GPU always reports a driver string), so the gate fails open rather than penalising an
    unknown reading.

    ``policy`` is the cycle's captured rule (start time already resolved); None reads the current settings. The
    split-remainder exemption is per node, so a caller passing a captured policy passes ``is_split_remainder`` too.
    """
    if is_rented:
        return 1.0
    below = driver_below_network_minimum if is_split_remainder else driver_below_minimum
    return 0.0 if below(driver_version, policy) else 1.0


class DefaultIncentive(BaseIncentive):
    """Default incentive algorithm.

    Implements the original scoring and weight distribution logic from the validator.
    This maintains backward compatibility with the existing incentive system.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.burn_share = self.policy.total_burn_emission

        # Metrics
        self.total_executors = 0
        self.successful_executors = 0
        self.failed_executors = 0
        
        # Incentive states
        self.total_mining_score = 0
        self.miner_incentives = {}
        self.mining_share = 1 - self.burn_share

    def _pre_process_job_result(self, hotkey: str, result: JobResult) -> JobResult:
        """Process a job result.

        Args:
            result: Job execution result to process
        """
        self.total_executors += 1
        result = self.calculate_executor_score(result)
        self._record_validation_failed_reason(result)
        self.total_mining_score += result.mining_score
        if result.job_score == 1.0:
            self.successful_executors += 1
        else:
            self.failed_executors += 1
        return result

    def _record_outdated_image_reason(self, result: JobResult) -> bool:
        """True when the executor image excludes this result from both pools: always for an UNOFFICIAL image, and for
        an OUTDATED one only on a node that was free when the image was read (DAH-6845). A rented OUTDATED node keeps
        its share, the free GPUs of a partly rented split node included; its report still travels on the result.
        """
        report = result.executor_image_report or {}
        status = report.get("status")
        # a report stored before rented_when_read existed (carried from Redis) falls back to the result's own rental state
        was_free_when_image_read = not report.get("rented_when_read", result.is_rented) and not result.is_split_remainder
        if status != "UNOFFICIAL" and not (status == "OUTDATED" and was_free_when_image_read):
            return False
        if not any(
            reason.reason == ZeroIncentiveReason.OUTDATED_EXECUTOR_IMAGE.value
            for reason in result.zero_incentive_reasons
        ):
            result.record_incentive_log(
                MinerLogLine.no_payout_because_outdated_executor_image(result, self.policy.executor_image_ref)
            )
        return True

    @staticmethod
    def _record_validation_failed_reason(result: JobResult) -> None:
        """A result whose run stopped at a failed check earns 0; record that check's code.

        A run that passed every check and still scored 0 (CPU truth, an outdated image) records nothing here: it
        names no check to fix. `calculate_executor_score` records why a rented node's halt scored 0.
        """
        if result.is_successful:
            return
        reason_code: str = MinerLogLine.validation_failure_code(result)
        if reason_code in RUN_ENDED_WITHOUT_FAILING:
            return
        if reason_code in (ExecutorImageMessages.OUTDATED.reason, ExecutorImageMessages.UNOFFICIAL.reason) and any(
            reason.reason == ZeroIncentiveReason.OUTDATED_EXECUTOR_IMAGE.value
            for reason in result.zero_incentive_reasons
        ):
            # the image check failed on the image: outdated_executor_image already says so
            return
        result.record_incentive_log(MinerLogLine.no_payout_because_validation_failed(result))

    def _post_process_job_result(self, hotkey: str, result: JobResult) -> JobResult:
        """Process a job result.

        Args:
            result: Job execution result to process
        """
        result.mining_share = self.mining_share
        result.total_mining_score = self.total_mining_score
        if result.mining_score is None:
            error_report: MinerLogLine = MinerLogLine.mining_score_missing(hotkey, result)
            result.record_incentive_log(error_report)
            return result

        result.incentive = (self.mining_share * result.mining_score / self.total_mining_score) if self.total_mining_score > 0 else 0.0
        self.miner_incentives[hotkey] = self.miner_incentives.get(hotkey, 0.0) + result.incentive
        report: MinerLogLine = MinerLogLine.mining_incentive_calculated(
            hotkey, result, self.total_mining_score, self.mining_share
        )
        result.record_incentive_log(report)
        return result

    def calculate_executor_score(
        self,
        job_result: JobResult,
    ) -> JobResult:
        """Calculate mining score for a single executor/job result.

        This method implements the original calc_job_score() logic from validator.py
        lines 146-199, including GPU count calculation, base scoring, and multipliers
        for sysbox runtime and uptime.

        Args:
            job_result: Job execution result to score

        Returns:
            JobResult with calculated mining score
        """
        if self._record_outdated_image_reason(job_result):
            job_result.mining_score = 0
            return job_result

        # Fallback for the legacy/default algorithm; rental_price records this among its
        # hard exclusions before it calls into DefaultIncentive.
        if job_result.is_hotkey_excluded_from_scoring:
            if not any(
                reason.reason == ZeroIncentiveReason.HOTKEY_EXCLUDED_FROM_SCORING.value
                for reason in job_result.zero_incentive_reasons
            ):
                job_result.record_incentive_log(
                    MinerLogLine.no_payout_because_hotkey_excluded_from_scoring(job_result)
                )
            job_result.mining_score = 0
            return job_result

        # Early exit check - if job score is 0, return immediately
        if not job_result.score:
            event = job_result.validation_event
            if job_result.is_rented and event and event.reason_code == TenantEnforcementMessages.ALREADY_RENTED.reason:
                # the rented halt reports job_score 1, so this zero never counts as a failed run: its event says why
                warning = (event.remediation or "").partition("WARNING: ")[2]
                if warning:
                    line = MinerLogLine.no_payout_because_rented_score_zeroed(job_result, warning)
                    job_result.record_incentive_log(line)
            job_result.mining_score = 0
            return job_result

        # Fallback for deployments using the legacy/default incentive algorithm
        # directly. The active rental_price algorithm handles this before it
        # calls into DefaultIncentive.
        if job_result.is_in_maintenance or (job_result.is_new_rentals_paused and not job_result.is_rented):
            logger.info(
                _m(
                    "Executor excluded from mining pool - paused for new rentals or in maintenance",
                    extra=get_extra_info(
                        {
                            "executor_id": str(job_result.executor_info.uuid),
                            "gpu_model": job_result.gpu_model,
                            "gpu_count": job_result.gpu_count,
                            "reason": "provider_maintenance" if job_result.is_in_maintenance else "new_rentals_paused",
                            "score": 0,
                            "pool": "none",
                        }
                    ),
                )
            )
            job_result.mining_score = 0
            return job_result

        # GPU count calculation
        job_result.total_gpu_count = self.total_gpu_model_count_map.get(job_result.gpu_model, 0)
        if not job_result.total_gpu_count:
            job_result.mining_score = 0
            return job_result

        # Base score calculation
        job_result.gpu_portion = self.rates.gpu_portions[job_result.gpu_model]
        job_result.mining_score = job_result.score * job_result.gpu_portion * job_result.gpu_count / job_result.total_gpu_count

        # Sysbox is required: a rented node without it scores 0 (an idle one already fails SysboxRequiredCheck)
        job_result.sysbox_multiplier = 1 if job_result.sysbox_runtime else 0

        # Minimum NVIDIA driver multiplier; rented executors are exempt.
        job_result.driver_multiplier = get_min_driver_multiplier(
            job_result.nvidia_driver_version, is_rented=job_result.is_rented, policy=self.policy.driver
        )

        # Uptime multiplier
        if self.policy.skip_collateral_penalty or job_result.collateral_deposited:
            job_result.uptime_multiplier = 1
        else:
            uptime_in_minutes = self.rates.uptime_minutes[self.rates.uptime_key(job_result.executor_info)]
            job_result.uptime_multiplier = (
                1
                - self.policy.portion_for_uptime
                + self.policy.portion_for_uptime
                * min(1, uptime_in_minutes / self.policy.uptime_required_minutes)
            )

        # Apply multiplier
        rental_tier_factor: float = self._rental_tier_factor(job_result)
        job_result.mining_score *= (
            job_result.sysbox_multiplier
            * job_result.uptime_multiplier
            * job_result.driver_multiplier
            * rental_tier_factor
        )
        line: MinerLogLine = MinerLogLine.mining_score_calculated(job_result, rental_tier_factor)
        job_result.record_incentive_log(line)
        logger.info(line.as_internal_log())
        # a rented node zeroed for no Sysbox must say why (the idle path has its own reason)
        if job_result.is_rented and job_result.sysbox_multiplier == 0:
            job_result.record_incentive_log(MinerLogLine.no_payout_because_rented_sysbox_not_confirmed(job_result))
        return job_result

    def _rental_tier_factor(self, job_result: JobResult) -> float:
        """Share of the mining score a rented FLEX or spot node keeps; 1.0 for every other node."""
        return 1.0

    def weights_before_referrals(
        self, miners: list[bittensor.NeuronInfo] | list[ScoringMiner]
    ) -> tuple[dict[str, float], dict[str, float]]:
        # Excluded miners return their allocation to the burn pool before referrals.
        burn_scores = self.burn_service.calculate_burn_scores(
            miners=miners,
            burn_share=self.burn_share,  # burn-emission share sourced from shared config (DAH-2274)
        )
        cycle_scores = dict(burn_scores)
        for miner in miners:
            # Check if miner is a burner
            if miner.hotkey in cycle_scores:
                continue
            cycle_scores[miner.hotkey] = self.miner_incentives.get(miner.hotkey, 0.0)

        self._burn_excluded_hotkey_scores(cycle_scores, burn_scores)

        return cycle_scores, burn_scores

    def _burn_excluded_hotkey_scores(self, cycle_scores: dict[str, float], burn_scores: dict[str, float]) -> None:
        """Zero every SCORING_EXCLUDED_HOTKEYS hotkey and give what it held to the burn hotkeys.

        Its executors were already scored 0 in every pool, so this is normally a no-op; it is the
        last guard for any path that still left a score on it. The amount moves to the burn
        hotkeys in proportion to their burn scores, so the cycle total and every other miner's
        share stay as they were. A burner is never touched. With no burn score the amount is
        dropped, and set_weights' normalization spreads it over the rest.
        """
        excluded_hotkeys = self.policy.excluded_hotkeys
        if not excluded_hotkeys:
            return
        freed: float = 0.0
        for hotkey in sorted(excluded_hotkeys):
            if hotkey in burn_scores or hotkey not in cycle_scores:
                continue
            freed += max(cycle_scores[hotkey], 0.0)
            cycle_scores[hotkey] = 0.0
        if freed <= 0:
            return
        logger.warning(
            _m(
                "Excluded hotkey still held a score at final weights; moved to burn",
                extra=get_extra_info({"freed_score": freed}),
            )
        )
        burn_total: float = sum(burn_scores.values())
        if burn_total <= 0:
            return
        for burner, score in burn_scores.items():
            cycle_scores[burner] += freed * score / burn_total

    def apply_referral_pool(
        self,
        cycle_scores: dict[str, float],
        burn_scores: dict[str, float],
        miners: list[bittensor.NeuronInfo] | list[ScoringMiner],
        referral_weights: dict[str, float],
    ) -> None:
        """DAH-2251 — fund referral rewards from RESIDUAL BURN, split across referrers by EMA.

        A fixed share (``settings.REFERRAL_EMISSION_SHARE``, default 0.0 = inert) of the
        cycle's total emission is redirected from the residual burn pool to the miners who
        referred paying customers, in proportion to each referrer's EMA of referred revenue
        (read from the backend feed via ``ReferralFeedClient``, fail-closed).

        Invariants (why this is safe):
        - **Miners are never diluted.** The pool is drawn ONLY from ``burn_scores``; every
          non-burn miner's score is left untouched. Value simply moves from burn hotkeys to
          referrer hotkeys, so the total is unchanged and — after ``set_weights`` normalizes
          the accumulated scores — each miner keeps its exact share while only burn shrinks.
        - **Rental-share keeps first claim.** ``burn_scores`` is already the burn left AFTER
          the rental-share (idle) pool took its cut, and the pool is capped at that residual,
          so a short burn shrinks referral — never the rental-share and never the miners.
          Spot pay and secure-floor top-ups (``unbucketed_share``) are also taken before this
          residual, so the referral pool shrinks first when they grow.
        - **Fail closed.** An unset/zero/NaN share, an unreachable/stale/empty feed, no
          residual burn, or no eligible referrer all leave the weight vector exactly as it
          was — no referral emission that cycle.
        """
        share = self.policy.referral_emission_share
        if not (share > 0):
            return

        ema = referral_weights
        if not ema:
            return

        # Eligible referrers: present in THIS cycle's miner list, positive EMA, and never a
        # burn slot (a burner must not also collect referral emission) nor a
        # SCORING_EXCLUDED_HOTKEYS hotkey (it earns no emission at all). Note `miners` is
        # already filtered by SubtensorClient.fetch_miners to serving axons plus burners,
        # so a referrer whose axon is not serving is not eligible -- same bar as mining.
        cycle_hotkeys = {miner.hotkey for miner in miners}
        excluded_hotkeys = self.policy.excluded_hotkeys
        eligible = {
            hk: e
            for hk, e in ema.items()
            if hk in cycle_hotkeys and hk not in burn_scores and hk not in excluded_hotkeys and e > 0
        }
        total_ema = sum(eligible.values())
        if total_ema <= 0:
            # The feed named referrers but none cleared the bar. Silent here would hide a
            # real misconfiguration (e.g. the backend publishing deregistered hotkeys), so
            # log it -- unlike the inert-share and empty-feed paths above, which are either
            # the default state or already logged by the client.
            logger.warning(
                _m(
                    "[_apply_referral_pool] Referral feed had weights but no eligible referrer",
                    extra=get_extra_info(
                        {
                            "feed_hotkeys": len(ema),
                            "cycle_miners": len(cycle_hotkeys),
                            "burn_hotkeys": len(burn_scores),
                        }
                    ),
                ),
            )
            return

        burn_total = sum(burn_scores.values())
        if burn_total <= 0:
            return  # no residual burn to draw from — miners are never touched

        total_score = sum(cycle_scores.values())
        referral_pool = min(share * total_score, burn_total)
        if referral_pool <= 0:
            return

        # Take the pool out of burn, proportionally across burn hotkeys. Each burner's cut is
        # its own fraction of a pool capped at burn_total, so no burn score can go negative.
        for hotkey, burn_score in burn_scores.items():
            cycle_scores[hotkey] = cycle_scores.get(hotkey, 0.0) - referral_pool * (burn_score / burn_total)

        # Distribute the pool across referrers by EMA — stacks on their mining/rental score.
        for hotkey, ema_value in eligible.items():
            cycle_scores[hotkey] = cycle_scores.get(hotkey, 0.0) + referral_pool * (ema_value / total_ema)

        logger.info(
            _m(
                "Referral emission pool applied",
                extra={
                    "referral_share": share,
                    "referral_pool": referral_pool,
                    "referrer_count": len(eligible),
                    "burn_before": burn_total,
                    "pool": "referral",
                },
            )
        )
