"""The kernel's list of a node's cards, taken from one hardware identity reading by the wave's own rules."""

from dataclasses import dataclass

from scheduler.commands.hardware_identity import HardwareIdentityReading, KernelCardReading, get_stat_rows
from scheduler.commands.machine_specs import MachineSpecsReading
from services.nvidia_devices import KernelGpuView, foreign_mounts_over_proc_nvidia_gpus
from services.task.checks.banned_provider import (
    KERNEL_VIEW_SOURCE_CONTAINER,
    KERNEL_VIEW_SOURCE_HOST,
    KernelGpuViews,
)

PROCFS = "proc"
UNREADABLE_KERNEL_GPU_VIEW = KernelGpuView(uuids=None, foreign_mounts=[])


@dataclass(frozen=True)
class HostKernelGpuViews:
    own_cards: KernelGpuView     # PID 1's entries for the cards under the session's own gpus directory
    every_card: KernelGpuView    # PID 1's whole list


def get_reported_gpu_uuids(machine_specs: MachineSpecsReading) -> list[str]:
    return [gpu_uuid for gpu_uuid in machine_specs.gpu_uuids.split(",") if gpu_uuid]


def build_kernel_gpu_view(cards: list[KernelCardReading]) -> KernelGpuView:
    # a card whose file names no uuid or no minor is not listed, as in the wave's read
    minor_by_uuid: dict[str, int] = {}
    bus_id_by_uuid: dict[str, str] = {}
    for card in cards:
        if card.gpu_uuid is None or card.device_minor is None:
            continue
        minor_by_uuid[card.gpu_uuid] = card.device_minor
        bus_id_by_uuid[card.gpu_uuid] = card.bus_id.lower()
    return KernelGpuView(
        uuids=list(minor_by_uuid) or None, foreign_mounts=[], minors=minor_by_uuid or None, pcis=bus_id_by_uuid or None
    )


def has_procfs_file_for_every_listed_card(view: KernelGpuView, cards: list[KernelCardReading]) -> bool:
    procfs_file_count = sum(1 for card in cards if card.information_file.filesystem == PROCFS)
    return procfs_file_count >= len(view.uuids or [])


def get_information_files_text(cards: list[KernelCardReading]) -> str:
    return "\n".join(get_stat_rows([card.information_file for card in cards]))


def get_container_kernel_gpu_view(reading: HardwareIdentityReading) -> KernelGpuView:
    # the session's own list, as the wave's `read_kernel_gpu_view`
    own_cards = list(reading.gpu_cards)
    foreign_mounts = foreign_mounts_over_proc_nvidia_gpus(
        "\n".join(reading.gpu_mounts), get_information_files_text(own_cards)
    )
    if foreign_mounts:
        return KernelGpuView(uuids=None, foreign_mounts=foreign_mounts)
    view = build_kernel_gpu_view(own_cards)
    return view if has_procfs_file_for_every_listed_card(view, own_cards) else UNREADABLE_KERNEL_GPU_VIEW


def get_host_kernel_gpu_views(reading: HardwareIdentityReading) -> HostKernelGpuViews:
    # PID 1's lists, as the wave's `read_host_kernel_gpu_views`
    own_cards = list(reading.gpu_cards)
    init_cards = list(reading.init_gpu_cards)
    init_table_foreign_mounts = foreign_mounts_over_proc_nvidia_gpus(
        "\n".join(reading.init_gpu_mounts), get_information_files_text(init_cards), host_view=True
    )
    if init_table_foreign_mounts:
        return HostKernelGpuViews(
            own_cards=UNREADABLE_KERNEL_GPU_VIEW,
            every_card=KernelGpuView(uuids=None, foreign_mounts=init_table_foreign_mounts),
        )
    # the session's own entry names pick its cards, so its own gpus path is judged too, every entry by its name
    own_entry_paths = [card.information_file.path for card in own_cards]
    own_path_foreign_mounts = foreign_mounts_over_proc_nvidia_gpus(
        "\n".join(reading.gpu_mounts),
        "\n".join([get_information_files_text(own_cards), *own_entry_paths]),
        allow_reset_binds=True,
    )
    if own_path_foreign_mounts:
        withheld_view = KernelGpuView(uuids=None, foreign_mounts=own_path_foreign_mounts)
        return HostKernelGpuViews(own_cards=withheld_view, every_card=withheld_view)
    own_bus_ids = {card.bus_id for card in own_cards}
    own_cards_view = build_kernel_gpu_view([card for card in init_cards if card.bus_id in own_bus_ids])
    every_card_view = build_kernel_gpu_view(init_cards)
    if not has_procfs_file_for_every_listed_card(every_card_view, init_cards):
        return HostKernelGpuViews(own_cards=UNREADABLE_KERNEL_GPU_VIEW, every_card=UNREADABLE_KERNEL_GPU_VIEW)
    return HostKernelGpuViews(own_cards=own_cards_view, every_card=every_card_view)


def get_kernel_gpu_views(reading: HardwareIdentityReading) -> KernelGpuViews:
    # this node's list and the view it came from, chosen as the wave's `kernel_gpu_view_with_source`
    host_views = get_host_kernel_gpu_views(reading)
    if host_views.own_cards.uuids:
        return KernelGpuViews(
            host_views.own_cards,
            KERNEL_VIEW_SOURCE_HOST,
            get_container_kernel_gpu_view(reading),
            host_views.every_card.uuids,
        )
    if host_views.own_cards.foreign_mounts:
        return KernelGpuViews(host_views.own_cards, KERNEL_VIEW_SOURCE_CONTAINER, UNREADABLE_KERNEL_GPU_VIEW, None)
    return KernelGpuViews(
        get_container_kernel_gpu_view(reading), KERNEL_VIEW_SOURCE_CONTAINER, UNREADABLE_KERNEL_GPU_VIEW, None
    )


def get_attachable_gpu_uuids(reading: HardwareIdentityReading) -> list[str]:
    # the cards the rental create finds by uuid, as the wave's `query_gpu_minor_map_from_proc`
    own_bus_ids = {card.bus_id for card in reading.gpu_cards}
    init_view = build_kernel_gpu_view([card for card in reading.init_gpu_cards if card.bus_id in own_bus_ids])
    return init_view.uuids or build_kernel_gpu_view(list(reading.gpu_cards)).uuids or []
