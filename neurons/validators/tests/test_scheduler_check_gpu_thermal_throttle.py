"""DAH-8032: the gpu_thermal_throttle rule on the machine specs reading, with its own memory between readings."""

from datetime import UTC, datetime

from scheduler.checks.base import CheckInput, Decision, Verdict
from scheduler.checks.gpu_thermal_throttle import (
    BrakeSighting,
    GpuThermalThrottleCheck,
    GpuThermalThrottleFailure,
    GpuThermalThrottleMemory,
    GpuThermalThrottleUnknown,
)
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.targets import Node
from test_scheduler_machine_specs import (
    H100_UUIDS,
    build_machine_specs_reading,
    build_raw_machine_specs,
)

from daos.scheduler_check_state import SchedulerCheckStateDao, dump_to_json_value
from models.scheduler_check_state import SchedulerCheckState
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.task.checks.gpu_thermal_throttle import (
    CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN,
    CLOCKS_EVENT_REASON_HW_SLOWDOWN,
    CLOCKS_EVENT_REASON_SW_THERMAL_SLOWDOWN,
    THERMAL_HOLD_SECONDS,
)

CHECKED_AT = 1_765_000_000.0
SECONDS_PER_HOUR = 3600
NODE = Node(executor_id="executor-1", miner_hotkey="miner-hotkey", is_rented=False, rented_pods=())
MAX_CLOCK_MHZ = 1980
IDLE = {"gpu.utilization": 0, "gpu.graphics_speed": 345, "gpu.clocks_event_reasons": 0}
BUSY_CLEAN = {"gpu.utilization": 100, "gpu.graphics_speed": MAX_CLOCK_MHZ, "gpu.clocks_event_reasons": 0}
COLLAPSED = {
    "gpu.utilization": 100,
    "gpu.graphics_speed": 345,
    "gpu.clocks_event_reasons": CLOCKS_EVENT_REASON_SW_THERMAL_SLOWDOWN,
}
THERMAL_AT_FULL_CLOCK = {**COLLAPSED, "gpu.graphics_speed": MAX_CLOCK_MHZ}
CONFIRMABLE_BRAKE = {
    "gpu.utilization": 100,
    "gpu.graphics_speed": MAX_CLOCK_MHZ,
    "gpu.clocks_event_reasons": CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN | CLOCKS_EVENT_REASON_HW_SLOWDOWN,
}


def decide_on_cards(
    first_card: dict, second_card: dict, memory: GpuThermalThrottleMemory | None = None
) -> Decision:
    raw_document = build_raw_machine_specs()
    for gpu_detail, card_reading in zip(raw_document["data_gpu"]["gpu_details"], (first_card, second_card)):
        gpu_detail.update({"gpu.max_graphics_speed": MAX_CLOCK_MHZ, **card_reading})
    return GpuThermalThrottleCheck().decide_verdict(
        CheckInput(
            target=NODE,
            readings={ReadMachineSpecs: build_machine_specs_reading(raw_document)},
            backend_data=RentedExecutorsResponse(executors={}),
            memory=memory,
            checked_at=CHECKED_AT,
        )
    )


def hold_on_first_card(renewed_seconds_ago: float = SECONDS_PER_HOUR) -> GpuThermalThrottleMemory:
    return GpuThermalThrottleMemory(
        held_gpu_uuids=(H100_UUIDS[0],), hold_renewed_at=CHECKED_AT - renewed_seconds_ago
    )


def test_idle_cards_are_ok():
    # Arrange / Act
    decision = decide_on_cards(IDLE, IDLE)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.findings == ()
    assert decision.next_memory.held_gpu_uuids == ()


def test_a_busy_card_at_half_its_clock_with_a_thermal_bit_fails_and_is_held():
    # Arrange / Act
    decision = decide_on_cards(COLLAPSED, BUSY_CLEAN)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == GpuThermalThrottleFailure.GPU_THERMAL_COLLAPSE
    assert [finding.uuid for finding in decision.evidence.findings] == [H100_UUIDS[0]]
    assert decision.next_memory.held_gpu_uuids == (H100_UUIDS[0],)


def test_a_thermal_bit_at_full_clock_is_ok_with_its_finding():
    # Arrange / Act
    decision = decide_on_cards(THERMAL_AT_FULL_CLOCK, BUSY_CLEAN)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.findings[0].reasons == ("sw_thermal_slowdown",)
    assert decision.evidence.findings[0].collapsed is False


def test_a_held_card_read_idle_is_unknown_and_stays_held():
    # Arrange
    memory = hold_on_first_card()

    # Act
    decision = decide_on_cards(IDLE, IDLE, memory)

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason == GpuThermalThrottleUnknown.HELD_CARD_NEEDS_LOAD_READING
    assert decision.next_memory == memory


def test_a_held_card_read_busy_without_a_slowdown_bit_is_ok_and_released():
    # Arrange
    memory = hold_on_first_card()

    # Act
    decision = decide_on_cards(BUSY_CLEAN, IDLE, memory)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.next_memory.held_gpu_uuids == ()


def test_a_held_card_no_longer_listed_is_released():
    # Arrange
    memory = GpuThermalThrottleMemory(
        held_gpu_uuids=("GPU-00000000-1111-2222-3333-444444444444",), hold_renewed_at=CHECKED_AT
    )

    # Act
    decision = decide_on_cards(IDLE, IDLE, memory)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.next_memory.held_gpu_uuids == ()


def test_a_hold_not_renewed_for_its_whole_span_is_dropped():
    # Arrange
    memory = hold_on_first_card(renewed_seconds_ago=THERMAL_HOLD_SECONDS)

    # Act
    decision = decide_on_cards(IDLE, IDLE, memory)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.next_memory.held_gpu_uuids == ()


def test_a_first_confirmable_brake_is_ok_and_remembered():
    # Arrange / Act
    decision = decide_on_cards(CONFIRMABLE_BRAKE, BUSY_CLEAN)

    # Assert
    assert decision.verdict is Verdict.OK
    assert [sighting.gpu_uuid for sighting in decision.next_memory.brake_sightings] == [H100_UUIDS[0]]


def test_a_confirmable_brake_seen_in_an_earlier_reading_fails():
    # Arrange
    memory = GpuThermalThrottleMemory(
        brake_sightings=(BrakeSighting(gpu_uuid=H100_UUIDS[0], first_seen_at=CHECKED_AT - SECONDS_PER_HOUR),)
    )

    # Act
    decision = decide_on_cards(CONFIRMABLE_BRAKE, BUSY_CLEAN, memory)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == GpuThermalThrottleFailure.GPU_THERMAL_COLLAPSE
    assert decision.next_memory.held_gpu_uuids == (H100_UUIDS[0],)


def test_a_busy_reading_without_the_brake_forgets_the_sighting():
    # Arrange
    memory = GpuThermalThrottleMemory(
        brake_sightings=(BrakeSighting(gpu_uuid=H100_UUIDS[0], first_seen_at=CHECKED_AT - SECONDS_PER_HOUR),)
    )

    # Act
    decision = decide_on_cards(BUSY_CLEAN, BUSY_CLEAN, memory)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.next_memory.brake_sightings == ()


def test_the_memory_reads_back_from_the_check_table():
    # Arrange
    memory = decide_on_cards(COLLAPSED, CONFIRMABLE_BRAKE).next_memory
    check = GpuThermalThrottleCheck()
    saved_state = SchedulerCheckState(
        target_id=NODE.target_id,
        check_name=check.name,
        executor_id=NODE.executor_id,
        family=check.family,
        memory=dump_to_json_value(memory),
        next_due_at=datetime.fromtimestamp(CHECKED_AT, UTC),
    )

    # Act
    row = SchedulerCheckStateDao(checks=[check]).convert_state_to_row(saved_state)

    # Assert
    assert memory.brake_sightings and memory.held_gpu_uuids
    assert row.memory == memory
