"""Factory for creating incentive algorithm instances."""

from __future__ import annotations

import logging

from core.log_message import _m
from incentive.base import BaseIncentive
from incentive.config import IncentiveConfig
from incentive.default import DefaultIncentive
from incentive.policy import ScoringPolicy
from incentive.rates import ScoringRates
from incentive.rental_price import RentalPriceIncentive
from services.task.models import JobResult

logger = logging.getLogger(__name__)


class IncentiveFactory:
    """Factory for creating incentive algorithm instances.

    Uses a registry pattern to allow dynamic registration of new algorithms.
    """

    _registry: dict[str, type[BaseIncentive]] = {}

    @classmethod
    def register(cls, name: str, incentive_class: type[BaseIncentive]) -> None:
        """Register a new incentive algorithm.

        Args:
            name: Algorithm name to register
            incentive_class: Incentive class to register

        Raises:
            ValueError: If name is already registered
        """
        if name in cls._registry:
            logger.warning(
                _m(
                    "Incentive algorithm already registered, overwriting",
                    extra={"algorithm_name": name},
                )
            )
        cls._registry[name] = incentive_class
        logger.info(
            _m(
                "Registered incentive algorithm",
                extra={"algorithm_name": name},
            )
        )

    @classmethod
    def create(
        cls,
        config: IncentiveConfig,
        rates: ScoringRates,
        jobs_results: dict[str, list[JobResult]],
        total_gpu_model_count_map: dict,
        *,
        policy: ScoringPolicy,
    ) -> BaseIncentive:
        """Create an incentive algorithm instance based on configuration.

        Args:
            config: Incentive configuration
            rates: Captured prices, GPU portions, uptime and referral weights

        Returns:
            Instantiated incentive algorithm

        Raises:
            ValueError: If algorithm name not found in registry
        """
        algorithm = config.algorithm
        if algorithm not in cls._registry:
            available = list(cls._registry.keys())
            raise ValueError(
                f"Unknown incentive algorithm: {algorithm}. "
                f"Available algorithms: {available}"
            )

        incentive_class = cls._registry[algorithm]

        logger.info(
            _m(
                "Creating incentive algorithm",
                extra={"algorithm_name": algorithm},
            )
        )
        return incentive_class(
            config, rates, jobs_results, total_gpu_model_count_map, policy=policy
        )


# Register algorithms
IncentiveFactory.register("default", DefaultIncentive)
IncentiveFactory.register("rental_price", RentalPriceIncentive)
