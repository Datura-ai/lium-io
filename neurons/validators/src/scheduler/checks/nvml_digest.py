from dataclasses import dataclass
from enum import StrEnum

from lium_core.shared_config import SharedConfigClient

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.targets import Node
from services.const import LIB_NVIDIA_ML_DIGESTS, LIB_NVIDIA_ML_DIGESTS_AARCH64
from services.task.checks.nvml_digest import AARCH64_KEY_PREFIX

# a first mismatch is read once more before it fails
MISMATCH_RECHECK_MINUTES = 2


class NvmlDigestReason(StrEnum):
    DRIVER_MISSING = "driver_missing"
    DRIVER_UNKNOWN = "driver_unknown"
    DIGEST_UNREAD = "digest_unread"
    DIGEST_MISMATCH_UNCONFIRMED = "digest_mismatch_unconfirmed"
    DIGEST_MISMATCH = "digest_mismatch"


@dataclass(frozen=True)
class NvmlDigestMemory:
    mismatching_digest: str


@dataclass(frozen=True)
class NvmlDigestEvidence:
    driver: str
    expected_digest: str | None
    actual_digest: str
    is_confirmed_spoof: bool = False


class NvmlDigestCheck(Check[NvmlDigestMemory]):
    name = "nvml_digest"
    family = Family.READS
    target_kind = TargetKind.NODE
    memory_type = NvmlDigestMemory

    def __init__(self, *, shared_config_client: SharedConfigClient) -> None:
        self.shared_config_client = shared_config_client

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs()]

    def get_expected_digest(self, driver: str, is_aarch64: bool) -> str | None:
        # the shared config's map; the packaged table answers while the backend serves none
        served_digests = self.shared_config_client.config.nvml_ml_digests
        if is_aarch64:
            return served_digests.get(f"{AARCH64_KEY_PREFIX}{driver}") or LIB_NVIDIA_ML_DIGESTS_AARCH64.get(driver)
        return (served_digests or LIB_NVIDIA_ML_DIGESTS).get(driver)

    def decide_verdict(
        self, check_input: CheckInput[NvmlDigestMemory]
    ) -> Decision[NvmlDigestMemory, NvmlDigestEvidence]:
        # the node's libnvidia-ml digest against the known digest of its driver
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        specs = machine_specs.specs
        is_aarch64 = specs.get("machine_arch") == "aarch64"
        driver: str = (specs.get("gpu") or {}).get("driver") or ""
        actual_digest: str = (specs.get("md5_checksums") or {}).get("libnvidia_ml") or ""
        if not driver:
            return Decision(
                Verdict.FAILED,
                reason=NvmlDigestReason.DRIVER_MISSING,
                evidence=NvmlDigestEvidence(driver=driver, expected_digest=None, actual_digest=actual_digest),
            )

        expected_digest = self.get_expected_digest(driver, is_aarch64)
        evidence = NvmlDigestEvidence(driver=driver, expected_digest=expected_digest, actual_digest=actual_digest)
        if expected_digest is None:
            served_driver = f"{AARCH64_KEY_PREFIX}{driver}" if is_aarch64 else driver
            is_confirmed_spoof = served_driver in self.shared_config_client.config.nvml_invalid_drivers
            return Decision(
                Verdict.FAILED,
                reason=NvmlDigestReason.DRIVER_UNKNOWN,
                evidence=NvmlDigestEvidence(
                    driver=driver,
                    expected_digest=None,
                    actual_digest=actual_digest,
                    is_confirmed_spoof=is_confirmed_spoof,
                ),
            )
        if not actual_digest:
            # the node could not hash its library: neither a mismatch nor a confirmation, the memory stays as it was
            return Decision(
                Verdict.UNKNOWN, reason=NvmlDigestReason.DIGEST_UNREAD, next_memory=check_input.memory, evidence=evidence
            )
        if actual_digest == expected_digest:
            return Decision(Verdict.OK, evidence=evidence)

        mismatch_memory = NvmlDigestMemory(mismatching_digest=actual_digest)
        if check_input.memory == mismatch_memory:
            return Decision(
                Verdict.FAILED, reason=NvmlDigestReason.DIGEST_MISMATCH, next_memory=mismatch_memory, evidence=evidence
            )
        return Decision(
            Verdict.UNKNOWN,
            reason=NvmlDigestReason.DIGEST_MISMATCH_UNCONFIRMED,
            next_memory=mismatch_memory,
            evidence=evidence,
            recheck_after_minutes=MISMATCH_RECHECK_MINUTES,
        )
