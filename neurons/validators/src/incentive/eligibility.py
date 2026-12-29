"""Shared incentive eligibility checks."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from services.task_service import JobResult


def is_missing_discord_after_cutoff(job_result: JobResult) -> bool:
    return not job_result.provider_discord_connected


def earns_spot_rental_incentive(job_result: JobResult, *, enabled: bool | None = None) -> bool:
    """A rented spot node that earns rental incentive (ENABLE_SPOT_RENTAL_INCENTIVE).

    The same nodes as spot-node pay, while rented: the backend's provider_spot_executor_ids, so a
    node that is spot as a restriction (banned, pinned, or under a self-rent or untrusted-renter
    rental) keeps earning nothing. The free remainder of a partially rented one is not rented: it
    takes spot idle pay instead, so no GPU earns both.
    """
    if enabled is None:
        from core.config import settings

        enabled = settings.ENABLE_SPOT_RENTAL_INCENTIVE
    return (
        enabled
        and job_result.is_spot
        and job_result.is_on_spot_pay_list
        and job_result.is_rented
        and not job_result.is_split_remainder
    )
