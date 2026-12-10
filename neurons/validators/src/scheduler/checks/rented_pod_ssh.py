from dataclasses import dataclass, replace
from datetime import datetime

from core.config import settings
from protocol.vc_protocol.validator_requests import PodSshResult
from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.ssh_banner import ReadSshBanner, SshBannerReading
from scheduler.targets import RentedPod


@dataclass(frozen=True)
class PodSshMemory:
    has_ever_answered: bool = False
    misses_in_a_row: int = 0
    first_miss_at: datetime | None = None
    is_unreachable: bool = False


class RentedPodSshCheck(Check[PodSshMemory]):
    name = "rented_pod_ssh"
    family = Family.POD_WATCH
    target_kind = TargetKind.RENTED_POD
    memory_type = PodSshMemory

    def get_needed_commands(self, target: RentedPod) -> list[Command]:
        return [ReadSshBanner(node_ip_address=target.node_ip_address, ssh_port=target.ssh_port)]

    def decide_verdict(self, check_input: CheckInput[PodSshMemory]) -> Decision[PodSshMemory, None]:
        # one running pod's latest banner reading; pure, so prod readings can be replayed through it
        banner_reading: SshBannerReading = check_input.readings[ReadSshBanner]
        memory: PodSshMemory = check_input.memory or PodSshMemory()
        if banner_reading.banner_outcome is PodSshResult.BANNER:
            return Decision(Verdict.OK, next_memory=PodSshMemory(has_ever_answered=True))
        if not memory.has_ever_answered:
            # an image without sshd never alarms
            return Decision(Verdict.UNKNOWN, next_memory=memory)

        misses_in_a_row: int = memory.misses_in_a_row + 1
        # docker-proxy accepts for a dead sshd, and a busy pod does the same for a while
        misses_needed: int = (
            settings.RENTED_POD_WATCH_NO_BANNER_MISSES
            if banner_reading.banner_outcome is PodSshResult.NO_BANNER
            else settings.RENTED_POD_WATCH_MISSES
        )
        # once unreachable, any miss keeps it so, whatever its own threshold
        is_unreachable: bool = memory.is_unreachable or misses_in_a_row >= misses_needed
        next_memory: PodSshMemory = replace(
            memory,
            misses_in_a_row=misses_in_a_row,
            first_miss_at=memory.first_miss_at or banner_reading.measured_at,
            is_unreachable=is_unreachable,
        )
        if not is_unreachable:
            return Decision(Verdict.UNKNOWN, next_memory=next_memory)
        return Decision(Verdict.FAILED, reason=banner_reading.banner_outcome.value, next_memory=next_memory)
