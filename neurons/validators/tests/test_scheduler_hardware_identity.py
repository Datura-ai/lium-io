"""DAH-8032: the hardware identity reading and the kernel GPU views taken from it."""

from pydantic import TypeAdapter
from scheduler.commands.hardware_identity import (
    FileReading,
    HardwareIdentityReading,
    KernelCardReading,
    ReadHardwareIdentity,
)
from scheduler.kernel_gpu_views import (
    get_attachable_gpu_uuids,
    get_container_kernel_gpu_view,
    get_host_kernel_gpu_views,
    get_kernel_gpu_views,
)
from test_scheduler_machine_specs import H100_UUIDS

from services.task.checks.banned_provider import KERNEL_VIEW_SOURCE_CONTAINER, KERNEL_VIEW_SOURCE_HOST

BUS_IDS = ("0000:01:00.0", "0000:02:00.0")
OTHER_NODE_GPU_UUID = "GPU-00000000-aaaa-bbbb-cccc-000000000003"
OTHER_NODE_BUS_ID = "0000:03:00.0"
BOOT_ID = "0f8e7d6c-5b4a-4392-8170-6f5e4d3c2b1a"
PROC_MOUNT = "24 30 0:22 / /proc rw,nosuid - proc proc rw"
RUNTIME_TMPFS_MOUNT = "940 930 0:70 / /proc/driver/nvidia rw,nosuid - tmpfs tmpfs rw,mode=555"
GPUS_PATH_TMPFS_MOUNT = "941 940 0:71 / /proc/driver/nvidia/gpus rw - tmpfs tmpfs rw"
DMI_FILE_NAMES = ("sys_vendor", "product_name", "product_uuid", "board_serial")


def build_card_bind_mount(bus_id: str) -> str:
    # the runtime's bind of one card's own procfs directory
    gpus_path = f"/driver/nvidia/gpus/{bus_id}"
    return f"950 940 0:5 {gpus_path} /proc{gpus_path} ro,nosuid - proc proc rw"


def build_card_wire(
    bus_id: str,
    gpu_uuid: str | None,
    device_minor: int | None = 0,
    filesystem: str | None = "proc",
    kind: str | None = "regular empty file",
) -> dict:
    return {
        "bus_id": bus_id,
        "information_file": {
            "path": f"/proc/driver/nvidia/gpus/{bus_id}/information",
            "filesystem": filesystem,
            "kind": kind,
        },
        "gpu_uuid": gpu_uuid,
        "device_minor": device_minor,
    }


def build_card_wires(gpu_uuids: tuple[str, ...]) -> list[dict]:
    return [
        build_card_wire(bus_id, gpu_uuid, device_minor)
        for device_minor, (bus_id, gpu_uuid) in enumerate(zip(BUS_IDS, gpu_uuids, strict=False))
    ]


def build_hardware_identity_wire(**changed_keys) -> dict:
    # the document of a node whose session shares the host's PID namespace and holds both of its cards
    return {
        "gpu_mounts": [RUNTIME_TMPFS_MOUNT, *(build_card_bind_mount(bus_id) for bus_id in BUS_IDS)],
        "gpu_cards": build_card_wires(H100_UUIDS),
        "init_gpu_mounts": [],
        "init_gpu_cards": build_card_wires(H100_UUIDS),
        "dmi_mounts": [],
        "dmi_files": [
            {"path": f"/sys/devices/virtual/dmi/id/{name}", "filesystem": "sysfs", "kind": "regular file"}
            for name in DMI_FILE_NAMES
        ],
        "dmi_product_uuid": "00000000-0000-0000-0000-00000000000a",
        "dmi_board_serial": "TEST-BOARD-A",
        "boot_id_mounts": [PROC_MOUNT],
        "boot_id_file": {
            "path": "/proc/sys/kernel/random/boot_id",
            "filesystem": "proc",
            "kind": "regular empty file",
        },
        "boot_id": BOOT_ID,
        **changed_keys,
    }


def build_hardware_identity_reading(**changed_keys) -> HardwareIdentityReading:
    return TypeAdapter(ReadHardwareIdentity.reading_type).validate_python(build_hardware_identity_wire(**changed_keys))


def build_reading_of_a_session_with_its_own_pid_namespace(**changed_keys) -> HardwareIdentityReading:
    # PID 1 is the session's own init, so its mount table and its root are the session's again
    own_wire = build_hardware_identity_wire(**changed_keys)
    return build_hardware_identity_reading(
        **changed_keys, init_gpu_mounts=own_wire["gpu_mounts"], init_gpu_cards=own_wire["gpu_cards"]
    )


def test_the_wire_document_is_read_with_its_nested_cards_and_files():
    # Act
    reading = build_hardware_identity_reading(gpu_cards=build_card_wires(H100_UUIDS[:1]), init_gpu_cards=[])

    # Assert
    assert reading.gpu_cards == (
        KernelCardReading(
            bus_id=BUS_IDS[0],
            information_file=FileReading(
                path=f"/proc/driver/nvidia/gpus/{BUS_IDS[0]}/information",
                filesystem="proc",
                kind="regular empty file",
            ),
            gpu_uuid=H100_UUIDS[0],
            device_minor=0,
        ),
    )
    assert reading.init_gpu_cards == ()
    assert reading.boot_id_file == FileReading(
        path="/proc/sys/kernel/random/boot_id", filesystem="proc", kind="regular empty file"
    )
    assert (reading.dmi_product_uuid, reading.dmi_board_serial, reading.boot_id) == (
        "00000000-0000-0000-0000-00000000000a",
        "TEST-BOARD-A",
        BOOT_ID,
    )


def test_the_list_under_the_init_root_is_the_node_list_when_the_init_mount_table_is_a_host_table():
    # Arrange
    reading = build_hardware_identity_reading()

    # Act
    views = get_kernel_gpu_views(reading)

    # Assert
    assert views.source == KERNEL_VIEW_SOURCE_HOST
    assert views.view.uuids == list(H100_UUIDS)
    assert views.view.minors == {H100_UUIDS[0]: 0, H100_UUIDS[1]: 1}
    assert views.view.pcis == dict(zip(H100_UUIDS, BUS_IDS, strict=True))
    assert views.container.uuids == list(H100_UUIDS)
    assert views.host_all_uuids == list(H100_UUIDS)


def test_only_the_cards_under_the_session_own_directory_are_the_node_list_on_a_host_with_more_cards():
    # Arrange
    init_gpu_cards = [*build_card_wires(H100_UUIDS), build_card_wire(OTHER_NODE_BUS_ID, OTHER_NODE_GPU_UUID, 2)]
    reading = build_hardware_identity_reading(init_gpu_cards=init_gpu_cards)

    # Act
    views = get_kernel_gpu_views(reading)

    # Assert
    assert views.view.uuids == list(H100_UUIDS)
    assert views.host_all_uuids == [*H100_UUIDS, OTHER_NODE_GPU_UUID]


def test_the_session_own_list_is_the_node_list_when_the_init_mount_table_is_the_session_own():
    # Arrange
    reading = build_reading_of_a_session_with_its_own_pid_namespace()

    # Act
    views = get_kernel_gpu_views(reading)
    host_views = get_host_kernel_gpu_views(reading)

    # Assert
    assert views.source == KERNEL_VIEW_SOURCE_CONTAINER
    assert views.view.uuids == list(H100_UUIDS)
    assert views.host_all_uuids is None
    assert host_views.every_card.uuids is None
    assert host_views.every_card.foreign_mounts != []


def test_a_mount_that_is_not_procfs_on_the_gpus_path_withholds_the_list_and_is_named():
    # Arrange
    reading = build_hardware_identity_reading(gpu_mounts=[RUNTIME_TMPFS_MOUNT, GPUS_PATH_TMPFS_MOUNT])

    # Act
    views = get_kernel_gpu_views(reading)

    # Assert
    assert views.view.uuids is None
    assert views.view.foreign_mounts == ["/proc/driver/nvidia/gpus tmpfs"]
    assert views.source == KERNEL_VIEW_SOURCE_CONTAINER


def test_a_card_file_that_is_not_on_procfs_withholds_the_session_own_list_and_is_named():
    # Arrange
    card_on_tmpfs = build_card_wire(BUS_IDS[0], H100_UUIDS[0], filesystem="tmpfs", kind="regular file")
    reading = build_hardware_identity_reading(gpu_cards=[card_on_tmpfs])

    # Act
    view = get_container_kernel_gpu_view(reading)

    # Assert
    assert view.uuids is None
    assert view.foreign_mounts == [f"/proc/driver/nvidia/gpus/{BUS_IDS[0]}/information tmpfs"]


def test_a_card_without_a_file_placed_on_procfs_withholds_the_list_without_a_finding():
    # Arrange
    card_without_file_facts = build_card_wire(BUS_IDS[0], H100_UUIDS[0], filesystem=None, kind=None)
    reading = build_hardware_identity_reading(gpu_cards=[card_without_file_facts])

    # Act
    view = get_container_kernel_gpu_view(reading)

    # Assert
    assert (view.uuids, view.foreign_mounts) == (None, [])


def test_a_card_whose_file_names_no_minor_is_not_listed():
    # Arrange
    cards = [build_card_wire(BUS_IDS[0], H100_UUIDS[0], 0), build_card_wire(BUS_IDS[1], H100_UUIDS[1], None)]
    reading = build_hardware_identity_reading(gpu_cards=cards, init_gpu_cards=cards)

    # Act
    views = get_kernel_gpu_views(reading)

    # Assert
    assert views.view.uuids == [H100_UUIDS[0]]


def test_the_attachable_cards_are_the_init_root_entries_of_the_session_own_cards_else_the_session_own():
    # Arrange
    host_reading = build_hardware_identity_reading(init_gpu_cards=build_card_wires(H100_UUIDS[:1]))
    own_reading = build_hardware_identity_reading(init_gpu_cards=[])

    # Act
    attachable_on_host = get_attachable_gpu_uuids(host_reading)
    attachable_on_own = get_attachable_gpu_uuids(own_reading)

    # Assert
    assert attachable_on_host == [H100_UUIDS[0]]
    assert attachable_on_own == list(H100_UUIDS)
