from dataclasses import dataclass
from enum import StrEnum

from core.config import settings
from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.cycle_preparation import ReadCyclePreparation
from scheduler.commands.executor_image import (
    AskRegistryAboutExecutorImage,
    BuildPublication,
    ExecutorImageRegistryReading,
)
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.targets import Node
from services.executor_image_policy import ExecutorImageReport, ImageVerdict
from services.executor_rollout import PREVIOUS_RELEASE_CURRENT_CYCLES
from services.task.messages import ExecutorImageMessages

SECONDS_PER_BLOCK = 12
# the wave counts this span in its cycles; here it is the same span on the clock
PREVIOUS_RELEASE_CURRENT_SECONDS: float = PREVIOUS_RELEASE_CURRENT_CYCLES * settings.BLOCKS_FOR_JOB * SECONDS_PER_BLOCK


class ExecutorImageReason(StrEnum):
    OUTDATED = "outdated"
    UNOFFICIAL = "unofficial"
    EXPECTED_DIGEST_UNREAD = "expected_digest_unread"
    BUILD_PUBLICATION_UNREAD = "build_publication_unread"


FAILURE_REASON_BY_IMAGE_STATUS: dict[ImageVerdict, ExecutorImageReason] = {
    ImageVerdict.OUTDATED: ExecutorImageReason.OUTDATED,
    ImageVerdict.UNOFFICIAL: ExecutorImageReason.UNOFFICIAL,
}


@dataclass(frozen=True)
class ReplacedRelease:
    digest: str
    replaced_at: float    # unix time this node's check first saw the release after it


@dataclass(frozen=True)
class ExecutorImageMemory:
    expected_digest: str
    replaced_releases: tuple[ReplacedRelease, ...]    # only those still read as current


def get_memory_after_reading_expected_digest(
    memory: ExecutorImageMemory | None, expected_digest: str, checked_at: float
) -> ExecutorImageMemory:
    # the first release ever seen replaces nothing; a release that is expected again leaves the list
    if memory is None:
        return ExecutorImageMemory(expected_digest=expected_digest, replaced_releases=())
    replaced_releases = list(memory.replaced_releases)
    if memory.expected_digest != expected_digest:
        replaced_releases.append(ReplacedRelease(digest=memory.expected_digest, replaced_at=checked_at))
    still_current_releases = tuple(
        replaced_release
        for replaced_release in replaced_releases
        if replaced_release.digest != expected_digest
        and checked_at - replaced_release.replaced_at <= PREVIOUS_RELEASE_CURRENT_SECONDS
    )
    return ExecutorImageMemory(expected_digest=expected_digest, replaced_releases=still_current_releases)


def get_image_status_or_none(reading: ExecutorImageRegistryReading, memory: ExecutorImageMemory) -> ImageVerdict | None:
    # None when only the registry could tell an older release from an unpublished build, and it did not answer
    if reading.observed_digest is None:
        return ImageVerdict.UNOFFICIAL
    digests_read_as_current = [memory.expected_digest]
    for replaced_release in memory.replaced_releases:
        digests_read_as_current.append(replaced_release.digest)
    if reading.observed_digest in digests_read_as_current:
        return ImageVerdict.CURRENT
    if reading.build_publication is BuildPublication.REGISTRY_UNREACHABLE:
        return None
    if reading.build_publication is BuildPublication.NOT_PUBLISHED:
        return ImageVerdict.UNOFFICIAL
    return ImageVerdict.OUTDATED


class ExecutorImageCheck(Check):
    name = "executor_image"
    family = Family.READS
    target_kind = TargetKind.NODE
    memory_type = ExecutorImageMemory

    def __init__(self, preparation: ReadCyclePreparation | None = None) -> None:
        self.preparation = preparation

    def get_needed_commands(self, target: Node) -> list[Command]:
        commands: list[Command] = [ReadMachineSpecs(), AskRegistryAboutExecutorImage()]
        if self.preparation is not None:
            commands.append(self.preparation)
        return commands

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # the image the executor runs against the release the registry serves and the ones it just replaced
        reading: ExecutorImageRegistryReading = check_input.readings[AskRegistryAboutExecutorImage]
        if reading.session_tdx_attestation_passed is True:
            return Decision(Verdict.OK, reason=ExecutorImageMessages.SKIPPED.reason)
        if self.preparation is not None and reading.session_tdx_attestation_passed is None:
            return Decision(Verdict.UNKNOWN, reason="session_attestation_unavailable")
        if reading.expected_digest is None:
            return Decision(
                Verdict.UNKNOWN, reason=ExecutorImageReason.EXPECTED_DIGEST_UNREAD, next_memory=check_input.memory
            )
        if self.preparation is not None:
            preparation = check_input.readings[ReadCyclePreparation]
            policy = preparation.image_policy if preparation is not None else None
            if policy is None or policy.executor is None or policy.executor.digest != reading.expected_digest:
                return Decision(Verdict.UNKNOWN, reason="cycle_image_policy_unavailable")
            image_status = policy.report(reading.observed_digest).status
            if image_status is ImageVerdict.OUTDATED and (
                reading.observed_digest is None or reading.build_publication is BuildPublication.NOT_PUBLISHED
            ):
                image_status = ImageVerdict.UNOFFICIAL
            next_memory = None
        else:
            next_memory = get_memory_after_reading_expected_digest(
                check_input.memory, reading.expected_digest, check_input.checked_at
            )
            image_status = get_image_status_or_none(reading, next_memory)
        if image_status is None:
            return Decision(
                Verdict.UNKNOWN, reason=ExecutorImageReason.BUILD_PUBLICATION_UNREAD, next_memory=next_memory
            )
        is_rented = check_input.target.is_rented and bool(check_input.target.rental_pod_ids)
        report = ExecutorImageReport(
            status=image_status,
            observed_digest=reading.observed_digest,
            expected_ref=settings.EXECUTOR_IMAGE_REF,
            expected_digest=reading.expected_digest,
            rented_when_read=is_rented,
        )
        spec_values = {"executor_image": report.as_dict()}
        # a rental is never failed for its image: the published status and `rented_when_read` carry it to the payer
        if image_status is ImageVerdict.CURRENT or is_rented:
            return Decision(Verdict.OK, next_memory=next_memory, evidence=report, spec_values=spec_values)
        return Decision(
            Verdict.FAILED,
            reason=FAILURE_REASON_BY_IMAGE_STATUS[image_status],
            next_memory=next_memory,
            evidence=report,
            spec_values=spec_values,
        )
