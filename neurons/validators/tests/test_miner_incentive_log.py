"""Unit tests for the miner_incentive_log catalog (DAH-2327).

Direct coverage of every builder in the single catalog: the machine-readable
`reason` code, the plain-English message shown to the miner, the structured
fields, and that a line actually lands in JobResult.incentive_logs.
"""
import pytest
from datura.requests.miner_requests import ExecutorSSHInfo
from incentive.miner_incentive_log import MinerLogLine, ZeroIncentiveReason
from incentive.rental_limits import (
    InsufficientDisk,
    MissingFull8xCapability,
    PortLimitedRemainder,
    PowerCapIncapable,
)
from incentive.rental_price import RentalPriceIncentive
from services.task_service import JobResult

H200 = "NVIDIA H200"


def test_reason_enum_pins_the_stable_code_contract():
    # Append-only contract: dashboards and the backend (DAH-2340) key off these
    # exact strings. Renaming any value is a breaking change.
    assert {r.value for r in ZeroIncentiveReason} == {
        "banned_network_abuse",
        "spot_tier",
        "provider_discord_not_connected",
        "new_rentals_paused",
        "provider_maintenance",
        "miner_default_job",
        "hotkey_excluded_from_scoring",
        "gpu_model_not_eligible_for_unrented_incentive",
        "price_above_market_p90_soft_limit",
        "no_unrented_capacity_for_gpu_count",
        "nvidia_driver_below_minimum",
        "sysbox_not_enabled",
        "insufficient_disk_for_vram",
        "flagship_without_ncu_or_split",
        "cannot_apply_gpu_power_cap",
        "outdated_executor_image",
        "port_limited_remainder",
        "provider_email_not_confirmed",
        "spot_without_lium_filler",
        "spot_no_filler_revenue_for_gpu_config",
        "spot_no_headroom_at_burn_cap",
        "validation_failed",
        "rented_sysbox_not_confirmed",
        "disk_limited_remainder",
        "port_check_deferred_remainder",
        "insufficient_ram_for_vram",
        "filler_low_output",
        "rented_score_zeroed",
        "kernel_below_minimum",
    }


def test_constructor_returns_enum_reason():
    line = MinerLogLine.no_payout_because_spot_tier(_job())
    assert line.reason is ZeroIncentiveReason.SPOT_TIER
    assert line.reason == "spot_tier"  # StrEnum: JSON/string behaviour unchanged


def _job(**overrides) -> JobResult:
    base = dict(
        executor_info=ExecutorSSHInfo(
            uuid="exec-1",
            address="10.0.0.1",
            port=8080,
            ssh_username="root",
            ssh_port=22,
            python_path="/usr/bin/python3",
            root_dir="/tmp",
        ),
        score=1.0,
        job_score=1.0,
        job_batch_id="batch",
        log_status="success",
        log_text="ok",
        gpu_model=H200,
        gpu_count=8,
    )
    base.update(overrides)
    return JobResult(**base)


# ── Zero-incentive reason builders ───────────────────────────────────────────

@pytest.mark.parametrize(
    "build, expected_code, message_fragment",
    [
        (
            lambda job: MinerLogLine.no_payout_because_banned_network_abuse(job),
            "banned_network_abuse",
            "GPU on this node is banned",
        ),
        (lambda job: MinerLogLine.no_payout_because_spot_tier(job), "spot_tier", "spot tier"),
        (
            lambda job: MinerLogLine.no_payout_because_discord_not_connected(job),
            "provider_discord_not_connected",
            "Discord",
        ),
        (
            lambda job: MinerLogLine.no_payout_because_email_not_confirmed(job),
            "provider_email_not_confirmed",
            "A listed node stays listed and rented. Other listing and incentive requirements still apply.",
        ),
        (
            lambda job: MinerLogLine.no_payout_because_paused_for_new_rentals(job),
            "new_rentals_paused",
            "paused for new rentals",
        ),
        (
            lambda job: MinerLogLine.no_payout_because_running_own_default_job(job),
            "miner_default_job",
            "own default job",
        ),
        (
            lambda job: MinerLogLine.no_payout_because_hotkey_excluded_from_scoring(job),
            "hotkey_excluded_from_scoring",
            "excludes this hotkey from scoring",
        ),
        (
            lambda job: MinerLogLine.no_payout_because_gpu_model_not_in_unrented_program(job),
            "gpu_model_not_eligible_for_unrented_incentive",
            H200,
        ),
        (
            lambda job: MinerLogLine.no_payout_because_price_above_market_soft_limit(job, 3.842, 1.1),
            "price_above_market_p90_soft_limit",
            "soft price limit",
        ),
        (
            lambda job: MinerLogLine.no_payout_because_insufficient_disk_for_vram(
                job, InsufficientDisk(vram_gb=1128.0, disk_gb=500.0, rate=1.5)
            ),
            "insufficient_disk_for_vram",
            "GPU VRAM",
        ),
        (
            lambda job: MinerLogLine.no_payout_because_no_unrented_capacity_for_gpu_count(job, 8),
            "no_unrented_capacity_for_gpu_count",
            "no unrented-incentive capacity",
        ),
        (
            lambda job: MinerLogLine.no_payout_because_nvidia_driver_below_minimum(job, "580.178.04"),
            "nvidia_driver_below_minimum",
            "driver",
        ),
        (
            lambda job: MinerLogLine.no_payout_because_sysbox_not_enabled(job),
            "sysbox_not_enabled",
            "sysbox",
        ),
        (
            lambda job: MinerLogLine.no_payout_because_rented_sysbox_not_confirmed(job),
            "rented_sysbox_not_confirmed",
            "rented node",
        ),
        (
            lambda job: MinerLogLine.no_payout_because_full_8x_without_ncu_or_split(
                job,
                MissingFull8xCapability(
                    ncu_profiling_access="restricted", ncu_profiling_scrape_error=None
                ),
            ),
            "flagship_without_ncu_or_split",
            "NCU profiling",
        ),
        (
            lambda job: MinerLogLine.no_payout_because_cannot_apply_gpu_power_cap(
                job,
                PowerCapIncapable(container_cap_eff="00000000a80425fb", nvidiactl_owner_uid=0),
            ),
            "cannot_apply_gpu_power_cap",
            "CAP_SYS_ADMIN",
        ),
        (
            lambda job: MinerLogLine.no_payout_because_port_limited_remainder(
                job, PortLimitedRemainder(
                    available_port_count=2, required_port_count=4, free_split_count=4, paid_split_count=0, unpaid_gpu_count=4
                )
            ),
            "port_limited_remainder",
            "2 free port",
        ),
        (
            # below one whole split: no port remedy (DAH-3698 F15)
            lambda job: MinerLogLine.no_payout_because_port_limited_remainder(
                job, PortLimitedRemainder(
                    available_port_count=3, required_port_count=3, free_split_count=0, paid_split_count=0, unpaid_gpu_count=2
                )
            ),
            "port_limited_remainder",
            "fewer than its minimum rental",
        ),
        (
            # DAH-5851: a deferred cycle's filler ports are not the node's free ports; the pay after it is not promised,
            # it follows the next completed check's ports (review 6011537848)
            lambda job: MinerLogLine.no_payout_because_port_limited_remainder(
                job, PortLimitedRemainder(
                    available_port_count=2, required_port_count=3, free_split_count=3, paid_split_count=0,
                    unpaid_gpu_count=3, port_check_deferred=True,
                )
            ),
            "port_check_deferred_remainder",
            "depends on the free ports the next completed port check measures",
        ),
    ],
)
def test_zero_reason_constructor_code_and_message(build, expected_code, message_fragment):
    line = build(_job())
    assert line.reason == expected_code
    assert message_fragment.lower() in line.message.lower()
    assert line.fields["reason"] == expected_code
    assert line.fields["incentive"] == 0.0


def test_banned_network_abuse_message():
    line = MinerLogLine.no_payout_because_banned_network_abuse(_job())

    assert (
        line.message
        == "Provider or a GPU on this node is banned. Ineligible for scoring and rentals"
    )


def test_provider_ban_is_excluded_from_both_pools():
    incentive = object.__new__(RentalPriceIncentive)

    lines = incentive._reasons_excluded_from_both_pools(_job(is_provider_banned=True))

    assert [line.reason for line in lines] == [ZeroIncentiveReason.BANNED_NETWORK_ABUSE]


def test_spot_tier_carries_internal_log_message():
    line = MinerLogLine.no_payout_because_spot_tier(_job())
    assert line.internal_message == "Executor excluded from both pools - spot tier"


def test_spot_tier_message_lists_every_cause_of_spot_rating():
    message = MinerLogLine.no_payout_because_spot_tier(_job()).message
    assert "this executor is on the spot tier" not in message
    assert message.startswith("No subnet incentive: this executor is rated as spot for this cycle")
    for cause in (
        "set to Spot",
        "demoted for penalties",
        "Lium banned its hotkey by hand",
        "Lium pinned the machine as spot",
        "open rental",
        "contracted under the spot tier",
    ):
        assert cause in message
    assert "by Lium by hand" not in message
    assert "network abuse" not in message
    assert message.endswith("spot-rated executors do not earn subnet incentive.")


def test_discord_reason_carries_connected_flag_for_internal_log():
    job = _job()
    job.provider_discord_connected = False
    line = MinerLogLine.no_payout_because_discord_not_connected(job)
    assert line.internal_fields["provider_discord_connected"] is False
    assert line.internal_fields["pool"] == "none"


def test_to_internal_log_renders_internal_message_with_pool_fields():
    line = MinerLogLine.no_payout_because_spot_tier(_job())
    rendered: str = line.to_internal_log().to_full_string()

    assert "Executor excluded from both pools - spot tier" in rendered
    assert "spot_tier" in rendered
    assert '"pool": "none"' in rendered


def test_soft_limit_reason_computes_threshold_and_fields():
    # threshold = p90 3.842 * rate 1.1 = 4.2262
    job = _job()
    job.executor_info = job.executor_info.model_copy(update={"price_per_gpu": 4.23})
    line = MinerLogLine.no_payout_because_price_above_market_soft_limit(job, 3.842, 1.1)
    assert line.fields["soft_limit_threshold"] == 4.2262
    assert line.fields["machine_price_p90"] == 3.842
    assert "4.2262" in line.message
    assert "4.23" in line.message


def test_insufficient_disk_reason_keeps_the_two_numbers_apart():
    # The builder takes the measurement whole, but the message still has to name which
    # number is which: reading them the wrong way advises the miner to add disk he has.
    line = MinerLogLine.no_payout_because_insufficient_disk_for_vram(
        _job(), InsufficientDisk(vram_gb=1128.0, disk_gb=500.0, rate=1.5)
    )

    assert line.fields["total_vram_gb"] == 1128.0
    assert line.fields["total_disk_gb"] == 500.0
    assert line.fields["disk_unknown"] is False  # measured short: consumers may say "add disk"
    assert "500.0 GB of total disk but 1128.0 GB of GPU VRAM" in line.message
    assert "at least 1692.0 GB" in line.message


def test_no_capacity_reason_carries_bucket_fields():
    job = _job(max_cap=0, unrented_cap_multiplier=0.0, total_rental_cost=0.0)
    line = MinerLogLine.no_payout_because_no_unrented_capacity_for_gpu_count(job, count_bucket=8)
    assert line.fields["max_cap"] == 0
    assert line.fields["count_bucket"] == 8


def test_to_log_line_renders_message_and_reason_code():
    job = _job()
    entry = MinerLogLine.no_payout_because_spot_tier(job).to_log_line()

    assert "spot tier" in entry            # human message
    assert "spot_tier" in entry            # machine reason code in the structured payload
    assert str(job.executor_info.uuid) in entry


# ── Calculation-report builders ──────────────────────────────────────────────

@pytest.mark.parametrize(
    "line, message_fragment, expected_keys",
    [
        (
            MinerLogLine.mining_score_calculated(_job(mining_score=1.0)),
            "Mining score is calculated",
            ["mining_score", "gpu_portion", "driver_multiplier"],
        ),
        (
            MinerLogLine.mining_incentive_calculated("hk", _job(incentive=0.5), 0.83, 0.13),
            "Incentive score is calculated",
            ["mining_score", "total_mining_score", "mining_share", "incentive"],
        ),
        (
            MinerLogLine.rental_incentive_calculated("hk", _job(incentive=0.2), 8),
            "Rental price incentive",
            ["effective_rate", "rental_share", "count_bucket", "incentive"],
        ),
        (
            MinerLogLine.mining_score_missing("hk", _job()),
            "should not happen",
            ["score", "job_score", "gpu_model"],
        ),
    ],
)
def test_report_builder_message_and_keys(line, message_fragment, expected_keys):
    assert message_fragment.lower() in line.message.lower()
    for key in expected_keys:
        assert key in line.fields


def test_report_line_renders_string_and_builds_internal_log():
    job = _job(mining_score=1.0)
    line = MinerLogLine.mining_score_calculated(job)

    assert "Mining score is calculated" in line.to_log_line()

    # The same content is also available as an `_m` object for the internal logger.
    assert "Mining score is calculated" in line.as_internal_log().to_full_string()


# ── DAH-2340: structured zero-incentive reasons travel as data ────────────────

def test_to_incentive_reason_is_clean_subset_without_internal_fields() -> None:
    line = MinerLogLine.no_payout_because_discord_not_connected(_job(provider_discord_connected=False))
    reason = line.to_incentive_reason()

    assert reason.reason == "provider_discord_not_connected"
    assert reason.message_for_miner == line.message
    assert reason.context["executor_id"] == "exec-1"        # miner_log_fields ride along
    assert reason.context["incentive"] == 0.0
    # never leak internal-only observability data or duplicate the top-level code
    assert "internal_message" not in reason.context
    assert "pool" not in reason.context
    assert "reason" not in reason.context


def test_record_incentive_log_keeps_zero_reason_as_text_and_data() -> None:
    job = _job()
    job.record_incentive_log(MinerLogLine.no_payout_because_spot_tier(job))

    # human text path (unchanged, backward compatible)
    assert any("spot tier" in entry for entry in job.incentive_logs)
    # structured data path (new)
    assert [reason.reason for reason in job.zero_incentive_reasons] == [ZeroIncentiveReason.SPOT_TIER]


def test_record_incentive_log_ignores_calculation_reports_for_the_data_path() -> None:
    # A calc report has reason=None: it belongs in the log text but is NOT a zero-incentive reason.
    job = _job(mining_score=1.0)
    job.record_incentive_log(MinerLogLine.mining_score_calculated(job))

    assert job.incentive_logs                      # still logged as text
    assert job.zero_incentive_reasons == []        # but not surfaced as a structured reason
