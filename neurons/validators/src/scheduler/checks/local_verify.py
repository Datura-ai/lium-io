from dataclasses import dataclass, field

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command, ValidatorCommand
from scheduler.targets import Node
from services.local_verify_client import CAPABILITY, LocalVerifyClient
from services.node_host import node_owner


@dataclass(frozen=True)
class ReadExecutorVersion(ValidatorCommand):
    address: str
    port: int | None
    miner_hotkey: str
    client: LocalVerifyClient = field(compare=False, repr=False)

    async def run_on_validator(self) -> dict | None:
        if self.port is None:
            return None
        with node_owner(self.miner_hotkey):
            advertised = await self.client.advertised(self)
        if not advertised.answered:
            return None
        return {"capabilities": sorted(advertised.capabilities), "local_verify_port": advertised.local_verify_port}


class LocalVerifyCheck(Check):
    name = "local_verify"
    family = Family.READS
    target_kind = TargetKind.NODE

    def __init__(self, client: LocalVerifyClient) -> None:
        self.client = client

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadExecutorVersion(target.public_address, target.executor_port, target.miner_hotkey, self.client)]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # The capability read precedes the wave's choice of execution path. No challenge runs here.
        version = check_input.readings[ReadExecutorVersion]
        if version is None:
            return Decision(Verdict.UNKNOWN, reason="version_unreadable")
        if CAPABILITY not in version["capabilities"]:
            return Decision(Verdict.UNKNOWN, reason="not_advertised", evidence=version)
        if version["local_verify_port"] is None:
            return Decision(Verdict.UNKNOWN, reason="no_tunnel_port", evidence=version)
        return Decision(Verdict.UNKNOWN, reason="requires_wave_phase", evidence=version)
