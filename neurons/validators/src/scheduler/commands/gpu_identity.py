import base64
import binascii
import secrets
from dataclasses import dataclass
from typing import Any, ClassVar

from pydantic import BaseModel

from scheduler.commands.base import ChallengeCommand, Command, NodeCommand, OpenChallenge
from scheduler.commands.machine_specs import ReadMachineSpecs
from services.task.checks import gpu_attestation_identity as wave_identity


class CardIdentityReading(BaseModel):
    uuid: str
    chain: str | None = None
    report: str | None = None


@dataclass(frozen=True)
class ReadGpuIdentity(NodeCommand):
    nonce: str
    name: ClassVar[str] = "read_gpu_identity/1"
    reading_type: ClassVar[type] = list[CardIdentityReading]


@dataclass
class OpenGpuIdentity(OpenChallenge):
    node_command: ReadGpuIdentity
    gpu_uuids: tuple[str, ...]

    def judge_answer(self, node_answer: list[CardIdentityReading], seconds_waited: float) -> dict:
        # Bind each certificate and signed report to the validator's nonce and the GPU inventory in this pass.
        nonce = bytes.fromhex(self.node_command.nonce)
        verified, invalid, unavailable = {}, [], []
        by_uuid = {card.uuid: card for card in node_answer}
        ambiguous = len(by_uuid) != len(node_answer) or bool(by_uuid.keys() - set(self.gpu_uuids))
        for gpu_uuid in self.gpu_uuids:
            card = by_uuid.get(gpu_uuid)
            if not card or not card.chain or not card.report:
                unavailable.append(gpu_uuid)
                continue
            try:
                verified[gpu_uuid] = wave_identity.verify_gpu_evidence(
                    base64.b64decode(card.chain, validate=True), base64.b64decode(card.report, validate=True),
                    nonce, wave_identity.nvidia_root(),
                )
            except (wave_identity.AttestationInvalid, binascii.Error, ValueError):
                invalid.append(gpu_uuid)
        return {"nonce": self.node_command.nonce, "verified": verified, "invalid": invalid,
                "unavailable": unavailable, "ambiguous_inventory": ambiguous}

    def close(self) -> None:
        pass


@dataclass(frozen=True)
class ProveGpuIdentity(ChallengeCommand):
    def get_needed_node_commands(self) -> list[NodeCommand]:
        return [ReadMachineSpecs()]

    def open_challenge(self, readings_by_command: dict[Command, Any]) -> OpenGpuIdentity:
        uuids = tuple(sorted(set(filter(None, readings_by_command[ReadMachineSpecs()].gpu_uuids.split(",")))))
        return OpenGpuIdentity(ReadGpuIdentity(secrets.token_hex(wave_identity.NONCE_BYTES)), uuids)
