from datetime import UTC, datetime, timedelta

from pydantic import TypeAdapter
from scheduler.checks.base import CheckInput
from scheduler.checks.rented_pod_ssh import PodSshMemory, RentedPodSshCheck
from scheduler.commands.ssh_banner import ReadSshBanner, SshBannerReading
from scheduler.targets import RentedPod

from core.config import settings
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from protocol.vc_protocol.validator_requests import PodSshResult

CHECKED_AT = 1_765_000_000.0
BANNER = PodSshResult.BANNER
REFUSED = PodSshResult.REFUSED
NO_BANNER = PodSshResult.NO_BANNER
TIMEOUT = PodSshResult.TIMEOUT
POD = RentedPod(pod_id="pod-1", executor_id="executor-1", node_ip_address="192.0.2.10", ssh_port=40022)
STARTED_AT = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)


def replay_banner_outcomes(banner_outcomes: list[PodSshResult]) -> list[str]:
    # one reading a minute through the rule, each decision's memory handed to the next
    check = RentedPodSshCheck()
    memory: PodSshMemory | None = None
    verdicts: list[str] = []
    for minute, banner_outcome in enumerate(banner_outcomes):
        banner_reading = SshBannerReading(banner_outcome=banner_outcome, measured_at=STARTED_AT + timedelta(minutes=minute))
        decision = check.decide_verdict(
            CheckInput(
                target=POD,
                readings={ReadSshBanner: banner_reading},
                backend_data=RentedExecutorsResponse(executors={}),
                memory=memory,
                checked_at=CHECKED_AT,
            )
        )
        memory = decision.next_memory
        verdicts.append(decision.verdict.value)
    return verdicts


def test_pod_without_sshd_never_alarms():
    # Act
    verdicts = replay_banner_outcomes([TIMEOUT, TIMEOUT, TIMEOUT])

    # Assert
    assert verdicts == ["unknown"] * 3


def test_pod_fails_after_two_misses_once_it_answered():
    # Act
    verdicts = replay_banner_outcomes([BANNER, TIMEOUT, REFUSED])

    # Assert
    assert verdicts == ["ok", "unknown", "failed"]


def test_pod_one_miss_then_back_is_ok():
    # Act
    verdicts = replay_banner_outcomes([BANNER, TIMEOUT, BANNER])

    # Assert
    assert verdicts == ["ok", "unknown", "ok"]


def test_pod_no_banner_needs_its_own_count_of_misses():
    # Arrange
    no_banner_misses = settings.RENTED_POD_WATCH_NO_BANNER_MISSES

    # Act
    verdicts = replay_banner_outcomes([BANNER] + [NO_BANNER] * no_banner_misses)

    # Assert
    assert verdicts == ["ok"] + ["unknown"] * (no_banner_misses - 1) + ["failed"]


def test_pod_stays_unreachable_on_a_no_banner():
    # Act
    verdicts = replay_banner_outcomes([BANNER, TIMEOUT, TIMEOUT, NO_BANNER])

    # Assert
    assert verdicts == ["ok", "unknown", "failed", "failed"]


def test_pod_recovery_clears_the_miss_count():
    # Act
    verdicts = replay_banner_outcomes([BANNER, TIMEOUT, TIMEOUT, BANNER, TIMEOUT])

    # Assert
    assert verdicts == ["ok", "unknown", "failed", "ok", "unknown"]


def test_two_checks_share_one_command_for_the_same_pod():
    # Arrange
    first_check, second_check = RentedPodSshCheck(), RentedPodSshCheck()

    # Act
    commands = first_check.get_needed_commands(POD) + second_check.get_needed_commands(POD)

    # Assert
    assert len(set(commands)) == 1


def test_pod_ssh_memory_round_trips_through_json():
    # Arrange
    memory = PodSshMemory(has_ever_answered=True, misses_in_a_row=3, first_miss_at=STARTED_AT, is_unreachable=True)
    adapter = TypeAdapter(RentedPodSshCheck.memory_type)

    # Act
    restored = adapter.validate_json(adapter.dump_json(memory))

    # Assert
    assert restored == memory
