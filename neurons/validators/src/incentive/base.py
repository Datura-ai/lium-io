"""Abstract base class for incentive algorithms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING

from pydantic import BaseModel

from incentive.burn_service import BurnService
from incentive.config import IncentiveConfig
from incentive.policy import ScoringPolicy
from incentive.rates import ScoringRates
from services.task.models import JobResult

if TYPE_CHECKING:
    import bittensor

    from incentive.scoring import ScoringMiner


PortionObserver = Callable[["BaseIncentive"], None]


class BaseIncentive(ABC):
    """Abstract base class for incentive calculation algorithms.

    The referral feed is read only after the residual burn is known.
    """

    def __init__(
        self,
        config: IncentiveConfig,
        rates: ScoringRates,
        jobs_results: dict[str, list[JobResult]],
        total_gpu_model_count_map: dict,
        *,
        policy: ScoringPolicy,
    ):
        """Initialize the incentive algorithm.

        Args:
            config: Incentive configuration
            rates: Captured prices, GPU portions, uptime and referral weights
        """
        self.config = config
        self.rates = rates
        self.policy = policy
        self.burn_service = BurnService(self.policy)
        self.job_results = jobs_results
        self.total_gpu_model_count_map = total_gpu_model_count_map
        # set when the cycle has no TAO price to score with: the cycle then changes no weights
        self.price_missing = False
        # the burn no burner could take this cycle (no burner passed its coldkey check); settlement gives it to the
        # next verified burner, so the cycle's burn is kept instead of spread over the miners
        self.unburned_share = 0.0

    def calculate_mining_scores(self, observe_portions: PortionObserver | None = None) -> None:
        self.prepare_mining_scores()
        self.finish_mining_scores(self.rates, observe_portions)

    def prepare_mining_scores(self) -> None:
        # Each rented and free portion earns its share before a split node is merged.
        for hotkey, results in self.job_results.items():
            for result in results:
                result.is_hotkey_excluded_from_scoring = hotkey in self.policy.excluded_hotkeys or (
                    hotkey in self.policy.idle_excluded_hotkeys and not result.is_rented
                )
                self._pre_process_job_result(hotkey, result)

    def finish_mining_scores(self, rates: ScoringRates, observe_portions: PortionObserver | None = None) -> None:
        # The live cycle reads prices only after preparation has computed rental costs.
        self.rates = rates
        self._on_finish_pre_process()

        for hotkey, results in self.job_results.items():
            for result in results:
                self._post_process_job_result(hotkey, result)
                self._split_incentive_across_pools(result)

        if observe_portions is not None:
            observe_portions(self)

    @staticmethod
    def _split_incentive_across_pools(result: JobResult) -> None:
        """DAH-2467: the single place a scored result gets its rented/idle breakdown.

        A whole node earns from one pool only, so the pair is just its incentive on the
        side it was scored on. A partially rented split node is merged from two portions
        afterwards, which overwrites the pair with the real two-pool split.
        """
        if result.incentive is None:
            return
        rented: float = result.incentive if result.is_rented else 0.0
        result.set_incentive_split(rented, result.incentive - rented)

    def _pre_process_job_result(self, hotkey: str, result: JobResult) -> JobResult:
        """Callback before post-processing a job result.

        Args:
            result: Job execution result to process
        """
        pass


    def _post_process_job_result(self, hotkey: str, result: JobResult) -> JobResult:
        """Callback after post-processing a job result.

        Args:
            result: Job execution result to process
        """
        pass


    def _on_finish_pre_process(self) -> None:
        """Callback after pre-processing all job results.

        Args:
            None

        Returns:
            None
        """
        pass

    def get_snapshot(self) -> BaseModel | None:
        """Return a serializable snapshot of the current epoch state.

        Subclasses override this to expose their state for the /incentive-snapshot endpoint.
        """
        return None

    @abstractmethod
    def calculate_executor_score(
        self,
        job_result: JobResult,
    ) -> JobResult:
        """
        Calculate mining score for a single executor/job result.

        Args:
            job_result: Job execution result to score

        Returns:
            JobResult with calculated mining score
        """
        raise NotImplementedError

    def calculate_final_weights(
        self,
        miners: list[bittensor.NeuronInfo] | list[ScoringMiner],
    ) -> dict[str, float]:
        # Offline scoring already has the weights the live cycle reads after burning.
        cycle_scores, burn_scores = self.weights_before_referrals(miners)
        self.apply_referral_pool(cycle_scores, burn_scores, miners, self.rates.referral_weights)
        return cycle_scores

    @abstractmethod
    def weights_before_referrals(
        self, miners: list[bittensor.NeuronInfo] | list[ScoringMiner]
    ) -> tuple[dict[str, float], dict[str, float]]:
        raise NotImplementedError

    @abstractmethod
    def apply_referral_pool(
        self,
        cycle_scores: dict[str, float],
        burn_scores: dict[str, float],
        miners: list[bittensor.NeuronInfo] | list[ScoringMiner],
        referral_weights: dict[str, float],
    ) -> None:
        raise NotImplementedError
