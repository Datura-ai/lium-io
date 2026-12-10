from dataclasses import dataclass
from typing import ClassVar

from scheduler.commands.base import NodeCommand


@dataclass(frozen=True)
class FileReading:
    path: str    # as on the host, without the root it was read under
    # as `stat -f -c %T` names it; None when the path does not resolve
    filesystem: str | None
    # as `stat -c %F` names it, of the entry itself; None when there is no such entry
    kind: str | None


@dataclass(frozen=True)
class KernelCardReading:
    bus_id: str    # the entry's name under the driver's gpus directory
    information_file: FileReading
    # None when the `information` text is not readable or does not name it
    gpu_uuid: str | None
    device_minor: int | None


@dataclass(frozen=True)
class HardwareIdentityReading:
    # mount table lines are raw /proc/<pid>/mountinfo lines; values are not parsed on the node
    gpu_mounts: tuple[str, ...]
    gpu_cards: tuple[KernelCardReading, ...]
    # the same two as PID 1 has them
    init_gpu_mounts: tuple[str, ...]
    init_gpu_cards: tuple[KernelCardReading, ...]
    dmi_mounts: tuple[str, ...]
    dmi_files: tuple[FileReading, ...]
    # empty when the file is not readable
    dmi_product_uuid: str
    dmi_board_serial: str
    boot_id_mounts: tuple[str, ...]
    boot_id_file: FileReading
    boot_id: str


@dataclass(frozen=True)
class ReadHardwareIdentity(NodeCommand):
    # runs on the node through liumd; raw values only, each check judges its own
    active_worker_seconds = 0
    name: ClassVar[str] = "read_hardware_identity/1"
    reading_type: ClassVar[type] = HardwareIdentityReading


def get_stat_rows(files: list[FileReading]) -> list[str]:
    # the rows `stat -f -c '%n %T'` and `stat -c '%n|%F'` print for these files, which the wave's mount rules read
    filesystem_rows = [f"{file.path} {file.filesystem}" for file in files if file.filesystem is not None]
    kind_rows = [f"{file.path}|{file.kind}" for file in files if file.kind is not None]
    return filesystem_rows + kind_rows
