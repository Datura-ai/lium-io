"""A complete scoring run, independent of the validator loop and its clients."""

from dataclasses import dataclass
from datetime import datetime

from datura.requests.miner_requests import ExecutorSSHInfo
from pydantic import BaseModel, field_serializer

from incentive.base import BaseIncentive, PortionObserver
from incentive.config import IncentiveConfig
from incentive.factory import IncentiveFactory
from incentive.policy import ScoringPolicy
from incentive.rates import ScoringRates
from incentive.rental_models import RentalPriceSnapshot
from services.task.models import IncentiveFields, JobResult, MixedFormulaInputs


class ScoringMiner(BaseModel, frozen=True, from_attributes=True):
    uid: int | None
    hotkey: str
    coldkey: str | None


class ScoringInputs(BaseModel, frozen=True):
    config: IncentiveConfig
    policy: ScoringPolicy
    rates: ScoringRates
    miners: list[ScoringMiner]
    results_by_hotkey: dict[str, list[JobResult]]
    total_gpu_model_count_map: dict[str, int]

    @field_serializer("results_by_hotkey", mode="wrap")
    def serialize_results(self, results_by_hotkey, serialize):
        # JobResult omits internal fields on its public wire. A private replay needs them too.
        serialized = serialize(results_by_hotkey)
        for hotkey, rows in results_by_hotkey.items():
            for row, saved in zip(rows, serialized[hotkey], strict=True):
                for name, field in JobResult.model_fields.items():
                    if field.exclude:
                        saved[name] = getattr(row, name)
        return serialized

    def results_for_scoring(self) -> dict[str, list[JobResult]]:
        return {
            hotkey: [row.copy_for_scoring() for row in rows]
            for hotkey, rows in self.results_by_hotkey.items()
        }


class IncentiveResult(IncentiveFields, frozen=True):
    validation: JobResult
    mixed_formula_inputs: MixedFormulaInputs | None

    @property
    def executor_info(self) -> ExecutorSSHInfo:
        return self.validation.executor_info

    @property
    def is_spot(self) -> bool:
        return self.validation.is_spot

    def for_publication(self, scored_at: datetime | None) -> JobResult:
        # Start from the original whole node, including the unpublished rollout and express flags.
        row = self.validation.model_copy(update={**self.scoring_values(), "scored_at": scored_at})
        if self.mixed_formula_inputs is not None:
            row.record_mixed_formula_inputs(self.mixed_formula_inputs)
        return row


@dataclass(frozen=True)
class ScoredWave:
    results_by_hotkey: dict[str, list[IncentiveResult]]
    cycle_scores: dict[str, float]
    snapshot: RentalPriceSnapshot | None
    price_missing: bool
    total_executors: int
    successful_executors: int
    failed_executors: int
    unburned_share: float = 0.0

    def publication_results(self, scored_at: datetime | None) -> dict[str, list[JobResult]]:
        return {
            hotkey: [score.for_publication(scored_at) for score in scores]
            for hotkey, scores in self.results_by_hotkey.items()
        }


def calculate_incentive(
    inputs: ScoringInputs, *, observe_portions: PortionObserver | None = None
) -> ScoredWave:
    # Replay both phases without the live publication and referral reads between them.
    incentive = prepare_mining_scores(inputs)
    incentive.finish_mining_scores(inputs.rates, observe_portions)
    snapshot = incentive.get_snapshot()
    cycle_scores = incentive.calculate_final_weights(inputs.miners)
    return build_scored_wave(inputs, incentive, snapshot, cycle_scores)


def prepare_mining_scores(inputs: ScoringInputs) -> BaseIncentive:
    # A fresh working copy for one pass, including any partially rented nodes.
    incentive = IncentiveFactory.create(
        config=inputs.config,
        policy=inputs.policy,
        rates=inputs.rates,
        jobs_results=inputs.results_for_scoring(),
        total_gpu_model_count_map=inputs.total_gpu_model_count_map,
    )
    incentive.prepare_mining_scores()
    return incentive


def build_scored_wave(
    inputs: ScoringInputs,
    incentive: BaseIncentive,
    snapshot: RentalPriceSnapshot | None,
    cycle_scores: dict[str, float],
) -> ScoredWave:
    # Keep each score paired with the original whole validation row.
    return ScoredWave(
        results_by_hotkey={
            hotkey: [
                IncentiveResult.model_construct(
                    validation=original,
                    mixed_formula_inputs=scored._mixed_formula_inputs,
                    **scored.scoring_values(),
                )
                for original, scored in zip(rows, incentive.job_results[hotkey], strict=True)
            ]
            for hotkey, rows in inputs.results_by_hotkey.items()
        },
        cycle_scores=cycle_scores,
        snapshot=snapshot,
        price_missing=incentive.price_missing,
        total_executors=incentive.total_executors,
        successful_executors=incentive.successful_executors,
        failed_executors=incentive.failed_executors,
        unburned_share=incentive.unburned_share,
    )
