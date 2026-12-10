import asyncio
import logging
import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from scheduler.commands.base import Command, FollowUpCommand, NodeCommand
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from services.default_docker_image_digest_service import executor_build_published, fetch_executor_image_digest
from services.executor_image_policy import normalize_sha256_digest
from services.task.checks.executor_image import observed_executor_digest

logger = logging.getLogger(__name__)

EXPECTED_DIGEST_REFRESH_SECONDS: float = 60.0


class BuildPublication(StrEnum):
    # whether the registry holds the build the node runs, asked only when it is not the expected one
    NOT_ASKED = "not_asked"
    PUBLISHED = "published"
    NOT_PUBLISHED = "not_published"
    REGISTRY_UNREACHABLE = "registry_unreachable"


BUILD_PUBLICATION_BY_REGISTRY_ANSWER: dict[bool | None, BuildPublication] = {
    True: BuildPublication.PUBLISHED,
    False: BuildPublication.NOT_PUBLISHED,
    None: BuildPublication.REGISTRY_UNREACHABLE,
}


@dataclass(frozen=True)
class ExecutorImageRegistryReading:
    observed_digest: str | None    # None when the scrape does not say which container the executor runs in
    expected_digest: str | None    # None when the registry did not answer
    build_publication: BuildPublication
    session_tdx_attestation_passed: bool | None = None


async def read_expected_executor_digest_or_none() -> str | None:
    # None when the registry did not answer
    try:
        return normalize_sha256_digest(await fetch_executor_image_digest())
    except Exception:
        logger.exception("the executor release digest was not read")
        return None


class RefreshedExpectedExecutorDigest:
    """The registry's digest of the executor release, read once for every node that asks within the refresh period."""

    def __init__(self) -> None:
        self.read_task: asyncio.Task[str | None] | None = None
        self.read_started_at = 0.0

    async def get_expected_digest(self) -> str | None:
        # concurrent callers await the same read; None when the registry did not answer
        if self.read_task is None or self.is_read_stale_or_cancelled(self.read_task):
            self.read_started_at = time.monotonic()
            self.read_task = asyncio.create_task(read_expected_executor_digest_or_none())
        # shielded: one node's task timing out must not cancel the read the other nodes wait for
        return await asyncio.shield(self.read_task)

    def is_read_stale_or_cancelled(self, read_task: asyncio.Task[str | None]) -> bool:
        if not read_task.done():
            return False
        return read_task.cancelled() or time.monotonic() - self.read_started_at >= EXPECTED_DIGEST_REFRESH_SECONDS


expected_executor_digest = RefreshedExpectedExecutorDigest()


@dataclass(frozen=True)
class AskRegistryAboutExecutorImage(FollowUpCommand):
    def get_needed_node_commands(self) -> list[NodeCommand]:
        return [ReadMachineSpecs()]

    async def run_after_node_readings(self, readings_by_command: dict[Command, Any]) -> ExecutorImageRegistryReading:
        # the digest of the executor's own container from the scrape, against the registry of the executor release
        machine_specs: MachineSpecsReading = readings_by_command[ReadMachineSpecs()]
        if machine_specs.session_tdx_attestation_passed is True:
            return ExecutorImageRegistryReading(None, None, BuildPublication.NOT_ASKED, True)
        observed_digest = observed_executor_digest(machine_specs.specs)
        expected_digest = await expected_executor_digest.get_expected_digest()
        build_publication = BuildPublication.NOT_ASKED
        if observed_digest is not None and expected_digest is not None and observed_digest != expected_digest:
            build_publication = BUILD_PUBLICATION_BY_REGISTRY_ANSWER[await executor_build_published(observed_digest)]
        return ExecutorImageRegistryReading(
            observed_digest=observed_digest,
            expected_digest=expected_digest,
            build_publication=build_publication,
            session_tdx_attestation_passed=machine_specs.session_tdx_attestation_passed,
        )
