"""Economic settings shared by every executor and miner in one scoring run."""

from pydantic import BaseModel

from core.nvidia_driver import DriverPolicy
from incentive import config


class ScoringPolicy(BaseModel, frozen=True):
    total_burn_emission: float
    burner_slots: tuple[int, ...]
    burner_coldkeys: dict[int, str]
    referral_emission_share: float
    excluded_hotkeys: frozenset[str]
    idle_excluded_hotkeys: frozenset[str]
    skip_collateral_penalty: bool
    portion_for_uptime: float
    uptime_required_minutes: int
    enable_spot_rental_incentive: bool
    base_gpu_map: dict[str, str]
    machine_prices_p90: dict[str, float]
    soft_limit_price_rate: float
    driver: DriverPolicy
    executor_image_ref: str
    min_free_disk_gb: int
    enforce_min_kernel: bool = False  # a cycle saved before this rule replays without it

    @classmethod
    def current(cls) -> "ScoringPolicy":
        # A shared-config refresh during scoring must not change the rules for later rows.
        from core.config import get_total_burn_emission, settings, shared_client

        shared = shared_client.config
        # NaN disables referrals and must round-trip as zero, not JSON null.
        share = settings.REFERRAL_EMISSION_SHARE
        return cls(
            total_burn_emission=get_total_burn_emission(),
            burner_slots=settings.NEW_BURNERS,
            burner_coldkeys=settings.BURNER_COLDKEYS,
            referral_emission_share=min(share, 1.0) if share > 0 else 0.0,
            excluded_hotkeys=settings.get_scoring_excluded_hotkeys(),
            idle_excluded_hotkeys=settings.get_idle_incentive_excluded_hotkeys(),
            skip_collateral_penalty=settings.SKIP_COLLATERAL_PENALTY,
            portion_for_uptime=settings.PORTION_FOR_UPTIME,
            uptime_required_minutes=settings.UPTIME_REQUIRED_MINUTES,
            enable_spot_rental_incentive=settings.ENABLE_SPOT_RENTAL_INCENTIVE,
            base_gpu_map=config.BASE_GPU_MAP,
            machine_prices_p90=shared.machine_prices_p90,
            soft_limit_price_rate=shared.soft_limit_price_rate,
            driver=DriverPolicy.current(),
            executor_image_ref=settings.EXECUTOR_IMAGE_REF,
            min_free_disk_gb=settings.MIN_FREE_DISK_GB,
            enforce_min_kernel=settings.OLD_KERNEL_IDLE_PAY_GATE_ENABLED,
        )
