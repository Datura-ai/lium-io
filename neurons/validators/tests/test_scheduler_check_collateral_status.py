"""DAH-8032: the collateral_status rule on the reader's answer, and the follow-up command that asks the reader."""

from decimal import Decimal

import pytest
from scheduler.checks.base import Decision, TargetKind, Verdict
from scheduler.checks.collateral_status import (
    CollateralStatusCheck,
    CollateralStatusEvidence,
    CollateralStatusUnknown,
)
from scheduler.commands import collateral_status as collateral_status_commands
from scheduler.commands.collateral_status import ReadCollateralStatus
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler_factories import NODE, build_check_input
from services.collateral_status import CollateralStatus
from test_scheduler_machine_specs import build_machine_specs_reading, build_raw_machine_specs

READ_COLLATERAL_STATUS = ReadCollateralStatus(miner_hotkey="miner-hotkey", executor_id="executor-1")


def decide_on(collateral_status: CollateralStatus) -> Decision:
    return CollateralStatusCheck().decide_verdict(build_check_input({ReadCollateralStatus: collateral_status}))


def test_the_check_runs_on_every_node_with_the_specs_and_the_reader_follow_up_for_that_node():
    # Arrange
    check = CollateralStatusCheck()

    # Act
    commands = check.get_needed_commands(NODE)

    # Assert
    assert commands == [ReadMachineSpecs(), READ_COLLATERAL_STATUS]
    assert check.target_kind is TargetKind.NODE


def test_a_deposited_collateral_is_ok_with_the_figures_as_evidence():
    # Arrange
    collateral_status = CollateralStatus(True, "1.0.2", None, Decimal("12.5"), Decimal("10"))

    # Act
    decision = decide_on(collateral_status)

    # Assert
    assert decision == Decision(
        Verdict.OK,
        evidence=CollateralStatusEvidence(
            collateral_deposited=True,
            contract_version="1.0.2",
            collateral_tao=Decimal("12.5"),
            required_tao=Decimal("10"),
            error_message=None,
        ),
    )


def test_a_missing_collateral_does_not_fail_the_node():
    # Arrange
    collateral_status = CollateralStatus(False, None, "requires 10 TAO", Decimal("1"), Decimal("10"))

    # Act
    decision = decide_on(collateral_status)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.collateral_deposited is False
    assert decision.evidence.error_message == "requires 10 TAO"
    assert decision.spec_values is None


def test_a_read_our_side_could_not_make_is_unknown():
    # Arrange
    collateral_status = CollateralStatus(False, None, "Collateral read failed: TimeoutError", read_failed=True)

    # Act
    decision = decide_on(collateral_status)

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason == CollateralStatusUnknown.READ_FAILED
    assert decision.evidence.error_message == "Collateral read failed: TimeoutError"


class FakeCollateralStatusReader:
    def __init__(self, collateral_status: CollateralStatus) -> None:
        self.collateral_status = collateral_status
        self.asked: list[dict] = []

    async def status(self, **asked) -> tuple[CollateralStatus, bool]:
        self.asked.append(asked)
        return self.collateral_status, False


def patch_reader(monkeypatch, reader: FakeCollateralStatusReader) -> None:
    monkeypatch.setattr(collateral_status_commands, "get_collateral_status_reader", lambda: reader)


@pytest.mark.asyncio
async def test_the_follow_up_asks_the_reader_with_the_scraped_gpu_model_and_count(monkeypatch):
    # Arrange
    collateral_status = CollateralStatus(True, "1.0.2")
    reader = FakeCollateralStatusReader(collateral_status)
    patch_reader(monkeypatch, reader)
    machine_specs = build_machine_specs_reading(build_raw_machine_specs())

    # Act
    reading = await READ_COLLATERAL_STATUS.run_after_node_readings({ReadMachineSpecs(): machine_specs})

    # Assert
    assert reading is collateral_status
    assert reader.asked == [
        {
            "miner_hotkey": "miner-hotkey",
            "executor_uuid": "executor-1",
            "gpu_model": machine_specs.gpu_details[0]["name"],
            "gpu_count": 2,
        }
    ]


@pytest.mark.asyncio
async def test_the_follow_up_asks_without_a_model_when_the_scrape_lists_no_gpu(monkeypatch):
    # Arrange
    reader = FakeCollateralStatusReader(CollateralStatus(False, None))
    patch_reader(monkeypatch, reader)
    machine_specs = build_machine_specs_reading({"gpu_scrape_error": "NVMLError(16)", "data_machine_arch": "x86_64"})

    # Act
    await READ_COLLATERAL_STATUS.run_after_node_readings({ReadMachineSpecs(): machine_specs})

    # Assert
    assert reader.asked[0]["gpu_model"] is None
    assert reader.asked[0]["gpu_count"] == 0

