"""DAH-2520 — unrented incentive disk/VRAM gate.

An unrented executor whose total disk is below its total GPU VRAM times
MIN_DISK_TO_VRAM_RATE forfeits the unrented rental incentive while staying active.
Always enforced (the flag was removed).
"""

from pathlib import Path

import pytest
from datura.requests.miner_requests import ExecutorSSHInfo

from incentive.config import IncentiveConfig
from incentive.miner_incentive_log import MinerLogLine
from incentive.policy import ScoringPolicy
from incentive.rental_price import RentalPriceIncentive
from tests.helpers import scoring_rates
from neurons.validators.tests.helpers import build_scrape_namespace
from services.task_service import JobResult

H200 = "NVIDIA H200"  # base model H200 is rental-eligible by default

MB_PER_GB = 1024
KB_PER_GB = 1024 ** 2


@pytest.fixture(autouse=True)
def _no_full_8x_gate(monkeypatch):
    # the 8x H200 jobs here are full 8x machines; the always-on full 8x gate has its own tests
    monkeypatch.setattr(RentalPriceIncentive, "_missing_full_8x_capability", lambda *_args: None)


def _build_incentive() -> RentalPriceIncentive:
    return RentalPriceIncentive(IncentiveConfig(), scoring_rates(), {}, {}, policy=ScoringPolicy.current())


def _make_job(
    *,
    vram_gb_per_gpu: float | None = 141.0,
    gpu_count: int = 8,
    disk_gb: float | None = 500.0,
    is_rented: bool = False,
    spec: dict | None = None,
) -> JobResult:
    if spec is None:
        spec = {}
        if vram_gb_per_gpu is not None:
            spec["gpu"] = {
                "details": [{"capacity": vram_gb_per_gpu * MB_PER_GB} for _ in range(gpu_count)]
            }
        if disk_gb is not None:
            spec["hard_disk"] = {"total": disk_gb * KB_PER_GB}

    return JobResult(
        spec=spec,
        executor_info=ExecutorSSHInfo(
            uuid="exec-1",
            address="10.0.0.1",
            port=8080,
            ssh_username="root",
            ssh_port=22,
            python_path="/usr/bin/python3",
            root_dir="/tmp",
            price_per_gpu=1.0,
        ),
        score=1.0,
        job_score=1.0,
        job_batch_id="batch",
        log_status="success",
        log_text="ok",
        gpu_model=H200,
        gpu_count=gpu_count,
        is_rented=is_rented,
        collateral_deposited=True,
        sysbox_runtime=True,
    )


def test_insufficient_disk_detects_machine_short_on_disk():
    # Arrange — 8 x 141 GB = 1128 GB VRAM on a 500 GB disk
    incentive = _build_incentive()

    # Act
    measured = incentive._insufficient_disk(_make_job())

    # Assert
    assert measured is not None
    assert measured.vram_gb == 1128.0
    assert measured.disk_gb == 500.0


MALFORMED_SPECS: list[dict] = [
    {"gpu": {"details": [{"capacity": "141 GB"}]}, "hard_disk": {"total": 1}},  # unparsable number
    {"gpu": {"details": [{"capacity": {"total": 1}}]}, "hard_disk": {"total": 1}},  # nested object
    {"gpu": ["details"], "hard_disk": {"total": 1}},                            # gpu is a list
    {"gpu": {"details": 8}, "hard_disk": {"total": 1}},                         # details not iterable
    {"gpu": {"details": ["141"]}, "hard_disk": {"total": 1}},                   # entry is not a dict
    {"gpu": {"details": [{"capacity": 1}]}, "hard_disk": "500"},                # hard_disk is a string
]


@pytest.mark.parametrize("spec", MALFORMED_SPECS)
def test_malformed_scrape_never_breaks_scoring(monkeypatch, spec):
    # Raising out of calculate_executor_score would cost EVERY miner this cycle's weights.
    incentive = _build_incentive()

    result = incentive.calculate_executor_score(_make_job(spec=spec))

    assert result.eligible_for_rental_share is True


def test_enforced_drops_rental_eligibility(monkeypatch):
    # Arrange — VRAM over disk and flag on
    incentive = _build_incentive()

    # Act
    result = incentive.calculate_executor_score(_make_job())

    # Assert — excluded from the rental pool, no mining either (active but no incentive)
    assert result.eligible_for_rental_share is False
    assert result.mining_score == 0


def test_a_node_whose_filler_run_volume_reads_as_free_disk_still_clears_the_gate():
    # DAH-5192: the scrape reports the filler run volume as free disk. The gate reads TOTAL disk,
    # which that move leaves alone, so the node stays on the side of the gate it was on.
    # Arrange — 8 x 141 GB = 1128 GB VRAM needs 1692 GB; 2000 GB disk with a 1561 GB run volume
    scrape_source = Path(__file__).resolve().parents[1] / "src" / "miner_jobs" / "machine_scrape.py"
    release_filler_cache = build_scrape_namespace(scrape_source, {"release_filler_cache"}, {})[
        "release_filler_cache"
    ]
    hard_disk = {
        "hard_disk_total": 2000 * KB_PER_GB,
        "hard_disk_used": 1800 * KB_PER_GB,
        "hard_disk_free": 200 * KB_PER_GB,
        "hard_disk_utilization": 90.0,
        "filler_released_kb": 1561 * KB_PER_GB,
    }

    # Act
    release_filler_cache(hard_disk)
    spec = {
        "gpu": {"details": [{"capacity": 141.0 * MB_PER_GB} for _ in range(8)]},
        "hard_disk": {"total": hard_disk["hard_disk_total"], "free": hard_disk["hard_disk_free"]},
    }

    # Assert
    assert hard_disk["hard_disk_free"] == 1761 * KB_PER_GB
    assert hard_disk["hard_disk_total"] == 2000 * KB_PER_GB
    assert _build_incentive()._insufficient_disk(_make_job(spec=spec)) is None


def test_an_unknown_containerd_root_fails_the_gate_closed():
    # the scrape could not tell where Docker's containerd store keeps containers, so it reported no
    # disk: that must not keep the incentive, or hiding the store's root would pass the gate
    spec = {
        "gpu": {"details": [{"capacity": 141 * MB_PER_GB} for _ in range(8)]},
        "hard_disk": {},
        "hard_disk_scrape_error": "RuntimeError(\"containerd root unknown: '/gone' is not on the host\")",
    }

    measured = _build_incentive()._insufficient_disk(_make_job(spec=spec))

    assert measured is not None
    assert (measured.vram_gb, measured.disk_gb, measured.disk_unknown) == (1128.0, 0.0, True)
    # the provider is told the disk could not be measured, not that it has 0 GB
    line = MinerLogLine.no_payout_because_insufficient_disk_for_vram(_make_job(spec=spec), measured)
    assert "0.0 GB of total disk" not in line.message
    assert "could not be measured" in line.message
    assert line.fields["total_disk_gb"] is None
    assert line.fields["disk_unknown"] is True
    # the marker's own reason reaches the provider, and installing ctr is not offered for a root off the host
    assert "'/gone' is not on the host" in line.message
    assert "Install containerd's ctr" not in line.message
    # switching image stores hides the node's existing containers, so the line never suggests it
    assert "containerd-snapshotter" not in line.message


def test_a_missing_ctr_is_the_only_unknown_root_told_to_install_ctr():
    spec = {
        "gpu": {"details": [{"capacity": 141 * MB_PER_GB} for _ in range(8)]},
        "hard_disk": {},
        "hard_disk_scrape_error": (
            "containerd root unknown: no ctr on the host, so containerd's loaded root cannot be asked"
        ),
    }

    measured = _build_incentive()._insufficient_disk(_make_job(spec=spec))
    line = MinerLogLine.no_payout_because_insufficient_disk_for_vram(_make_job(spec=spec), measured)

    assert measured.needs_ctr is True
    assert "Install containerd's ctr CLI" in line.message
    assert "no ctr on the host" in line.message


def test_the_gate_log_does_not_count_an_unknown_root_as_disk_short(monkeypatch):
    spec = {
        "gpu": {"details": [{"capacity": 141 * MB_PER_GB} for _ in range(8)]},
        "hard_disk": {},
        "hard_disk_scrape_error": "containerd root unknown: Docker reports no containerd address",
    }
    incentive = _build_incentive()
    measured = incentive._insufficient_disk(_make_job(spec=spec))
    logged = []
    monkeypatch.setattr("incentive.rental_price.logger.info", lambda message: logged.append(message))

    incentive._log_insufficient_disk(_make_job(spec=spec), measured)

    fields = logged[0].extra
    assert fields["total_disk_gb"] is None
    assert fields["disk_unknown"] is True


def test_an_unknown_containerd_root_stays_closed_after_verifyx_fills_the_totals():
    # VerifyX merges its own df totals under the scrape's ({**verifyx, **scraped}): the scrape
    # omitted totals, so a big other filesystem lands in hard_disk. The unknown-root marker still wins
    scraped_hard_disk: dict = {}
    verifyx_hard_disk = {"total": 14 * 1024 * KB_PER_GB, "free": 13 * 1024 * KB_PER_GB}
    spec = {
        "gpu": {"details": [{"capacity": 141 * MB_PER_GB} for _ in range(8)]},
        "hard_disk": {**verifyx_hard_disk, **scraped_hard_disk},
        "hard_disk_scrape_error": "RuntimeError(\"containerd root unknown: '/gone' is not on the host\")",
    }

    measured = _build_incentive()._insufficient_disk(_make_job(spec=spec))

    assert measured is not None
    assert (measured.disk_gb, measured.disk_unknown) == (0.0, True)
