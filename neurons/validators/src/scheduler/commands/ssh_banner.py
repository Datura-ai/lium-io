from dataclasses import dataclass
from datetime import UTC, datetime

from core.config import settings
from protocol.vc_protocol.validator_requests import PodSshResult
from scheduler.commands.base import ValidatorCommand
from services.task.checks.rented_pod_ssh import ConnectOutcome, tcp_connect_fault


@dataclass(frozen=True)
class SshBannerReading:
    banner_outcome: PodSshResult
    measured_at: datetime
    errno: int | None = None


@dataclass(frozen=True)
class ReadSshBanner(ValidatorCommand):
    node_ip_address: str
    ssh_port: int

    async def run_on_validator(self) -> SshBannerReading:
        measured_at: datetime = datetime.now(UTC)
        connect_outcome: ConnectOutcome = await tcp_connect_fault(
            self.node_ip_address, self.ssh_port, settings.RENTED_POD_SSH_PROBE_TIMEOUT_SECONDS
        )
        return SshBannerReading(banner_outcome=connect_outcome.result, measured_at=measured_at, errno=connect_outcome.errno)
