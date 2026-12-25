"""DAH-7683: with the flag on, a free node on a Linux kernel older than 6.16 earns no idle incentive."""

import pytest

from core.config import settings
from incentive.policy import ScoringPolicy
from tests.test_every_zero_incentive_reason import FULL_8X_SPEC, _codes, _idle_full_8x, _incentive


def _score(kernel: str | None, **overrides):
    return _incentive().calculate_executor_score(
        _idle_full_8x(gpu_count=4, spec={**FULL_8X_SPEC, "kernel": kernel}, **overrides)
    )


@pytest.fixture
def gate_on(monkeypatch):
    monkeypatch.setattr(settings, "OLD_KERNEL_IDLE_PAY_GATE_ENABLED", True)


def test_the_gate_is_off_by_default(monkeypatch):
    default = type(settings).model_fields["OLD_KERNEL_IDLE_PAY_GATE_ENABLED"].default
    assert default is False
    monkeypatch.setattr(settings, "OLD_KERNEL_IDLE_PAY_GATE_ENABLED", default)

    result = _score("6.8.0-149-generic")

    assert result.eligible_for_rental_share is True
    assert _codes(result) == []


@pytest.mark.parametrize("kernel", ["6.8.0-149-generic", "6.12.113+deb13-amd64", "6.15.11-generic", "5.15.0-100-generic"])
def test_an_old_kernel_earns_no_idle_pay(gate_on, kernel):
    result = _score(kernel)

    assert result.eligible_for_rental_share is False
    assert _codes(result) == ["kernel_below_minimum"]
    reason = result.zero_incentive_reasons[0]
    assert reason.context["kernel"] == kernel
    assert reason.context["required_kernel"] == "6.16"


@pytest.mark.parametrize("kernel", ["6.16.0-1-generic", "6.17.0-22-generic", "7.0.0-44-generic", "7.3.0-23-generic", "", None, "unknown", "9" * 5000 + ".1"])
def test_a_new_or_unknown_kernel_keeps_idle_pay(gate_on, kernel):
    result = _score(kernel)

    assert result.eligible_for_rental_share is True
    assert _codes(result) == []


def test_a_rented_node_is_not_touched(gate_on):
    assert "kernel_below_minimum" not in _codes(_score("6.8.0-149-generic", is_rented=True))


def test_the_free_part_of_a_partly_rented_node_is_exempt(gate_on):
    # its host cannot reboot while the rental runs
    assert "kernel_below_minimum" not in _codes(_score("6.8.0-149-generic", is_split_remainder=True))


def test_an_attested_cvm_is_exempt(gate_on):
    # it reports the kernel of the guest image, which the provider cannot change
    result = _score("6.9.0-dstack", attestation_digest="sha256:quote")

    assert result.eligible_for_rental_share is True
    assert _codes(result) == []


def test_a_cycle_saved_before_the_rule_replays_without_it(gate_on):
    saved = ScoringPolicy.current().model_dump(exclude={"enforce_min_kernel"})

    assert ScoringPolicy.model_validate(saved).enforce_min_kernel is False
