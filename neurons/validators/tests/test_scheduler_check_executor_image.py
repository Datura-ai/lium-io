"""DAH-8032: the executor_image rule on the registry reading, and the follow-up command that builds that reading."""

from dataclasses import replace

import pytest
from core.config import settings
from scheduler.checks.base import Decision, TargetKind, Verdict
from scheduler.checks.executor_image import (
    PREVIOUS_RELEASE_CURRENT_SECONDS,
    ExecutorImageCheck,
    ExecutorImageMemory,
    ExecutorImageReason,
    ReplacedRelease,
)
from scheduler.commands import executor_image as executor_image_commands
from scheduler.commands.cycle_preparation import CyclePreparation, ReadCyclePreparation
from scheduler.commands.executor_image import (
    AskRegistryAboutExecutorImage,
    BuildPublication,
    ExecutorImageRegistryReading,
    RefreshedExpectedExecutorDigest,
)
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.targets import Node
from scheduler_factories import CHECKED_AT, NODE, build_check_input
from services.executor_image_policy import ExecutorImageReport, ImageVerdict, build_expected_image_snapshot
from test_scheduler_machine_specs import build_machine_specs_reading, build_raw_machine_specs

EXPECTED_DIGEST = "sha256:" + "a" * 64
PREVIOUS_DIGEST = "sha256:" + "b" * 64
OTHER_DIGEST = "sha256:" + "c" * 64
RENTED_NODE = Node(
    executor_id="executor-1",
    miner_hotkey="miner-hotkey",
    public_address="203.0.113.7",
    is_rented=True,
    rental_pod_ids=frozenset({"pod-1"}),
    rented_pods=(),
)
MEMORY_OF_EXPECTED = ExecutorImageMemory(expected_digest=EXPECTED_DIGEST, replaced_releases=())


def decide_on(
    observed_digest: str | None,
    *,
    expected_digest: str | None = EXPECTED_DIGEST,
    build_publication: BuildPublication = BuildPublication.NOT_ASKED,
    memory: ExecutorImageMemory | None = MEMORY_OF_EXPECTED,
    node: Node = NODE,
    checked_at: float = CHECKED_AT,
) -> Decision:
    reading = ExecutorImageRegistryReading(
        observed_digest=observed_digest, expected_digest=expected_digest, build_publication=build_publication
    )
    check_input = build_check_input(
        {AskRegistryAboutExecutorImage: reading}, target=node, memory=memory, checked_at=checked_at
    )
    return ExecutorImageCheck().decide_verdict(check_input)


def build_report(status: ImageVerdict, observed_digest: str | None, *, is_rented: bool = False) -> ExecutorImageReport:
    return ExecutorImageReport(
        status=status,
        observed_digest=observed_digest,
        expected_ref=settings.EXECUTOR_IMAGE_REF,
        expected_digest=EXPECTED_DIGEST,
        rented_when_read=is_rented,
    )


def test_the_check_runs_on_every_node_with_the_specs_and_the_registry_follow_up():
    # Arrange
    check = ExecutorImageCheck()

    # Act
    commands = check.get_needed_commands(NODE)

    # Assert
    assert commands == [ReadMachineSpecs(), AskRegistryAboutExecutorImage()]
    assert check.target_kind is TargetKind.NODE


def test_the_expected_release_is_ok_and_published_as_current():
    # Arrange / Act
    decision = decide_on(EXPECTED_DIGEST)

    # Assert
    report = build_report(ImageVerdict.CURRENT, EXPECTED_DIGEST)
    assert decision == Decision(
        Verdict.OK,
        next_memory=MEMORY_OF_EXPECTED,
        evidence=report,
        spec_values={
            "executor_image": {
                "status": "CURRENT",
                "observed_digest": EXPECTED_DIGEST,
                "expected_ref": settings.EXECUTOR_IMAGE_REF,
                "expected_digest": EXPECTED_DIGEST,
                "rented_when_read": False,
            }
        },
    )


def test_a_published_older_release_fails_an_idle_node_as_outdated():
    # Arrange / Act
    decision = decide_on(OTHER_DIGEST, build_publication=BuildPublication.PUBLISHED)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == ExecutorImageReason.OUTDATED
    assert decision.spec_values == {"executor_image": build_report(ImageVerdict.OUTDATED, OTHER_DIGEST).as_dict()}


def test_a_build_the_registry_does_not_hold_fails_an_idle_node_as_unofficial():
    # Arrange / Act
    decision = decide_on(OTHER_DIGEST, build_publication=BuildPublication.NOT_PUBLISHED)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == ExecutorImageReason.UNOFFICIAL
    assert decision.evidence == build_report(ImageVerdict.UNOFFICIAL, OTHER_DIGEST)


def test_a_scrape_without_the_executor_digest_fails_an_idle_node_as_unofficial():
    # Arrange / Act
    decision = decide_on(None)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == ExecutorImageReason.UNOFFICIAL
    assert decision.spec_values == {"executor_image": build_report(ImageVerdict.UNOFFICIAL, None).as_dict()}


@pytest.mark.parametrize(
    ("build_publication", "published_status"),
    [(BuildPublication.PUBLISHED, ImageVerdict.OUTDATED), (BuildPublication.NOT_PUBLISHED, ImageVerdict.UNOFFICIAL)],
)
def test_a_rented_node_is_ok_and_its_status_is_published(build_publication, published_status):
    # Arrange / Act
    decision = decide_on(OTHER_DIGEST, build_publication=build_publication, node=RENTED_NODE)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.reason is None
    assert decision.spec_values == {
        "executor_image": build_report(published_status, OTHER_DIGEST, is_rented=True).as_dict()
    }


def test_an_unread_expected_digest_is_unknown_and_keeps_the_memory():
    # Arrange
    memory = ExecutorImageMemory(
        expected_digest=EXPECTED_DIGEST, replaced_releases=(ReplacedRelease(PREVIOUS_DIGEST, CHECKED_AT - 60),)
    )

    # Act
    decision = decide_on(OTHER_DIGEST, expected_digest=None, memory=memory)

    # Assert
    assert decision == Decision(
        Verdict.UNKNOWN, reason=ExecutorImageReason.EXPECTED_DIGEST_UNREAD, next_memory=memory
    )


def test_an_unreachable_registry_for_another_build_is_unknown():
    # Arrange / Act
    decision = decide_on(OTHER_DIGEST, build_publication=BuildPublication.REGISTRY_UNREACHABLE)

    # Assert
    assert decision == Decision(
        Verdict.UNKNOWN, reason=ExecutorImageReason.BUILD_PUBLICATION_UNREAD, next_memory=MEMORY_OF_EXPECTED
    )


def test_the_first_run_remembers_the_expected_release_and_replaces_nothing():
    # Arrange / Act
    decision = decide_on(PREVIOUS_DIGEST, build_publication=BuildPublication.PUBLISHED, memory=None)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.next_memory == MEMORY_OF_EXPECTED


def test_a_node_on_the_release_just_replaced_is_current():
    # Arrange
    memory = ExecutorImageMemory(expected_digest=PREVIOUS_DIGEST, replaced_releases=())

    # Act
    decision = decide_on(PREVIOUS_DIGEST, build_publication=BuildPublication.PUBLISHED, memory=memory)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence == build_report(ImageVerdict.CURRENT, PREVIOUS_DIGEST)
    assert decision.next_memory == ExecutorImageMemory(
        expected_digest=EXPECTED_DIGEST, replaced_releases=(ReplacedRelease(PREVIOUS_DIGEST, CHECKED_AT),)
    )


def test_a_replaced_release_is_outdated_once_its_span_is_over():
    # Arrange
    replaced_at = CHECKED_AT - PREVIOUS_RELEASE_CURRENT_SECONDS - 1
    memory = ExecutorImageMemory(
        expected_digest=EXPECTED_DIGEST, replaced_releases=(ReplacedRelease(PREVIOUS_DIGEST, replaced_at),)
    )

    # Act
    decision = decide_on(PREVIOUS_DIGEST, build_publication=BuildPublication.PUBLISHED, memory=memory)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == ExecutorImageReason.OUTDATED
    assert decision.next_memory == MEMORY_OF_EXPECTED


def test_a_second_release_keeps_the_span_of_the_one_replaced_before_it():
    # Arrange
    earlier_release = ReplacedRelease(OTHER_DIGEST, CHECKED_AT - 600)
    memory = ExecutorImageMemory(expected_digest=PREVIOUS_DIGEST, replaced_releases=(earlier_release,))

    # Act
    decision = decide_on(OTHER_DIGEST, build_publication=BuildPublication.PUBLISHED, memory=memory)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.next_memory == ExecutorImageMemory(
        expected_digest=EXPECTED_DIGEST,
        replaced_releases=(earlier_release, ReplacedRelease(PREVIOUS_DIGEST, CHECKED_AT)),
    )


def test_a_release_that_is_expected_again_leaves_the_replaced_list():
    # Arrange
    memory = ExecutorImageMemory(
        expected_digest=PREVIOUS_DIGEST, replaced_releases=(ReplacedRelease(EXPECTED_DIGEST, CHECKED_AT - 600),)
    )

    # Act
    decision = decide_on(EXPECTED_DIGEST, memory=memory)

    # Assert
    assert decision.next_memory == ExecutorImageMemory(
        expected_digest=EXPECTED_DIGEST, replaced_releases=(ReplacedRelease(PREVIOUS_DIGEST, CHECKED_AT),)
    )


class FakeRegistry:
    def __init__(self, expected_digest: str | None, is_build_published: bool | None, raises: bool = False) -> None:
        self.expected_digest = expected_digest
        self.is_build_published = is_build_published
        self.raises = raises
        self.expected_digest_read_count = 0
        self.asked_builds: list[str | None] = []

    async def fetch_executor_image_digest(self) -> str | None:
        self.expected_digest_read_count += 1
        if self.raises:
            raise RuntimeError("registry unreachable")
        return self.expected_digest

    async def executor_build_published(self, digest: str | None) -> bool | None:
        self.asked_builds.append(digest)
        return self.is_build_published


def patch_registry(monkeypatch, registry: FakeRegistry) -> None:
    monkeypatch.setattr(executor_image_commands, "fetch_executor_image_digest", registry.fetch_executor_image_digest)
    monkeypatch.setattr(executor_image_commands, "executor_build_published", registry.executor_build_published)
    monkeypatch.setattr(executor_image_commands, "expected_executor_digest", RefreshedExpectedExecutorDigest())


def build_node_readings(executor_digest: str | None) -> dict:
    # the scrape of a node whose executor container runs `executor_digest`; None leaves the container unnamed
    raw_document = build_raw_machine_specs()
    raw_document["data_docker"] = {
        "docker_container_id": "executor-container" if executor_digest else "",
        "docker_containers": [{"each_container_id": "executor-container", "each_digest": executor_digest}],
    }
    return {ReadMachineSpecs(): build_machine_specs_reading(raw_document)}


@pytest.mark.asyncio
async def test_the_follow_up_does_not_ask_about_the_build_of_a_node_on_the_expected_release(monkeypatch):
    # Arrange
    registry = FakeRegistry(EXPECTED_DIGEST, is_build_published=True)
    patch_registry(monkeypatch, registry)

    # Act
    reading = await AskRegistryAboutExecutorImage().run_after_node_readings(build_node_readings(EXPECTED_DIGEST))

    # Assert
    assert reading == ExecutorImageRegistryReading(EXPECTED_DIGEST, EXPECTED_DIGEST, BuildPublication.NOT_ASKED)
    assert registry.asked_builds == []


@pytest.mark.parametrize(
    ("is_build_published", "build_publication"),
    [
        (True, BuildPublication.PUBLISHED),
        (False, BuildPublication.NOT_PUBLISHED),
        (None, BuildPublication.REGISTRY_UNREACHABLE),
    ],
)
@pytest.mark.asyncio
async def test_the_follow_up_asks_the_registry_about_another_build(monkeypatch, is_build_published, build_publication):
    # Arrange
    registry = FakeRegistry(EXPECTED_DIGEST, is_build_published=is_build_published)
    patch_registry(monkeypatch, registry)

    # Act
    reading = await AskRegistryAboutExecutorImage().run_after_node_readings(build_node_readings(OTHER_DIGEST))

    # Assert
    assert reading == ExecutorImageRegistryReading(OTHER_DIGEST, EXPECTED_DIGEST, build_publication)
    assert registry.asked_builds == [OTHER_DIGEST]


@pytest.mark.asyncio
async def test_the_follow_up_reads_no_digest_from_a_scrape_that_does_not_name_the_executor_container(monkeypatch):
    # Arrange
    registry = FakeRegistry(EXPECTED_DIGEST, is_build_published=True)
    patch_registry(monkeypatch, registry)

    # Act
    reading = await AskRegistryAboutExecutorImage().run_after_node_readings(build_node_readings(None))

    # Assert
    assert reading == ExecutorImageRegistryReading(None, EXPECTED_DIGEST, BuildPublication.NOT_ASKED)
    assert registry.asked_builds == []


@pytest.mark.asyncio
async def test_an_unreachable_registry_is_a_reading_without_the_expected_digest(monkeypatch):
    # Arrange
    registry = FakeRegistry(EXPECTED_DIGEST, is_build_published=True, raises=True)
    patch_registry(monkeypatch, registry)

    # Act
    reading = await AskRegistryAboutExecutorImage().run_after_node_readings(build_node_readings(OTHER_DIGEST))

    # Assert
    assert reading == ExecutorImageRegistryReading(OTHER_DIGEST, None, BuildPublication.NOT_ASKED)
    assert registry.asked_builds == []


@pytest.mark.asyncio
async def test_the_expected_digest_is_read_once_for_the_nodes_that_ask_within_the_refresh_period(monkeypatch):
    # Arrange
    registry = FakeRegistry(EXPECTED_DIGEST, is_build_published=True)
    patch_registry(monkeypatch, registry)
    node_readings = build_node_readings(EXPECTED_DIGEST)

    # Act
    await AskRegistryAboutExecutorImage().run_after_node_readings(node_readings)
    await AskRegistryAboutExecutorImage().run_after_node_readings(node_readings)

    # Assert
    assert registry.expected_digest_read_count == 1


@pytest.mark.parametrize("target,expected_verdict", [
    (NODE, Verdict.FAILED), (RENTED_NODE, Verdict.OK),
    (replace(RENTED_NODE, rental_pod_ids=frozenset()), Verdict.FAILED),
])
def test_the_current_cycle_policy_decides_a_previous_image_even_when_node_memory_keeps_it(target, expected_verdict):
    snapshot = build_expected_image_snapshot(EXPECTED_DIGEST)
    preparation = CyclePreparation(100, snapshot, True, True)
    reading = ExecutorImageRegistryReading(PREVIOUS_DIGEST, EXPECTED_DIGEST, BuildPublication.PUBLISHED, False)
    memory = ExecutorImageMemory(EXPECTED_DIGEST, (ReplacedRelease(PREVIOUS_DIGEST, CHECKED_AT),))
    inputs = build_check_input({ReadCyclePreparation: preparation, AskRegistryAboutExecutorImage: reading},
                               target=target, memory=memory)

    decision = ExecutorImageCheck(ReadCyclePreparation(lambda: None)).decide_verdict(inputs)

    assert decision.verdict == expected_verdict
    assert decision.evidence.status == ImageVerdict.OUTDATED
    assert decision.evidence.rented_when_read == bool(target.rental_pod_ids)


@pytest.mark.parametrize("policy_digest", [None, OTHER_DIGEST])
def test_an_unobserved_or_changed_cycle_policy_leaves_the_image_unresolved(policy_digest):
    preparation = CyclePreparation(100, build_expected_image_snapshot(policy_digest), True, True)
    reading = ExecutorImageRegistryReading(PREVIOUS_DIGEST, EXPECTED_DIGEST, BuildPublication.PUBLISHED, False)
    inputs = build_check_input({ReadCyclePreparation: preparation, AskRegistryAboutExecutorImage: reading})

    decision = ExecutorImageCheck(ReadCyclePreparation(lambda: None)).decide_verdict(inputs)

    assert decision.verdict == Verdict.UNKNOWN
    assert decision.spec_values is None


@pytest.mark.asyncio
async def test_image_observation_uses_the_session_outcome_before_registry_access(monkeypatch):
    readings = build_node_readings(OTHER_DIGEST)
    registry = FakeRegistry(None, None)
    patch_registry(monkeypatch, registry)
    machine = ReadMachineSpecs()
    readings[machine] = readings[machine].model_copy(update={"session_tdx_attestation_passed": True})

    image_reading = await AskRegistryAboutExecutorImage().run_after_node_readings(readings)
    decision = ExecutorImageCheck(ReadCyclePreparation(lambda: None)).decide_verdict(
        build_check_input({AskRegistryAboutExecutorImage: image_reading, ReadCyclePreparation: None}))

    assert registry.expected_digest_read_count == 0 and not registry.asked_builds
    assert decision.verdict is Verdict.OK and decision.spec_values is None
