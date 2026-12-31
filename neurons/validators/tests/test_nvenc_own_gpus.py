"""The library that lets NVENC work in a pod with a part of the server's GPUs (services/assets/nvenc_own_gpus.c)."""

import ctypes
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from services import docker_service

SOURCE = Path(docker_service.__file__).parent / "assets" / "nvenc_own_gpus.c"
NO_GPU = 0xFFFFFFFF

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")


class RmControl(ctypes.Structure):
    _fields_ = [
        *((name, ctypes.c_uint32) for name in ("client", "object", "command", "flags")),
        ("params", ctypes.c_uint64),
        *((name, ctypes.c_uint32) for name in ("params_size", "status")),
    ]


def build(target: Path, *defines: str) -> Path:
    subprocess.run(["gcc", "-std=gnu11", "-shared", "-fPIC", *defines, "-o", target, SOURCE], check=True)
    return target


@pytest.mark.parametrize(
    ("command", "has_device_node", "expected"),
    [
        (0x201, True, [0x14100]),
        (0x201, False, [0x100, 0x14100, 0x4100]),  # none recognised: the driver's own list
        (0x202, True, [0x100, 0x14100, 0x4100]),  # another call
    ],
)
def test_only_the_pods_own_gpus_stay_in_the_drivers_list(tmp_path, command, has_device_node, expected):
    # an id is the PCI address: 0x100 (0000:01:00.0) has no /proc entry, 0x4100 (0000:41:00.0) no device node
    for bus, minor in (("0001:41:00.0", 5), ("0000:41:00.0", 6)):
        gpu = tmp_path / "proc/driver/nvidia/gpus" / bus
        gpu.mkdir(parents=True)
        (gpu / "information").write_text(f"Model: \t\t NVIDIA RTX\nDevice Minor: \t {minor}\n")
    (tmp_path / "dev").mkdir()
    if has_device_node:
        (tmp_path / "dev/nvidia5").touch()
    library = ctypes.CDLL(str(build(tmp_path / "lib.so", f'-DROOT="{tmp_path}"', "-DDRIVER_IOCTL(fd,request,arg)=0")))
    ids = (ctypes.c_uint32 * 32)(0x100, 0x14100, 0x4100, *[NO_GPU] * 29)
    control = RmControl(command=command, params=ctypes.addressof(ids), params_size=ctypes.sizeof(ids))

    assert library.ioctl(3, ctypes.c_ulong(0xC020462A), ctypes.byref(control)) == 0

    assert [gpu_id for gpu_id in ids if gpu_id != NO_GPU] == expected


@pytest.mark.parametrize(
    ("library", "loadable"),
    [("ours", True), ("another CPU's", False), ("one that crashes and prints nothing", False)],
)
def test_the_pod_loads_the_library_only_when_it_can(tmp_path, library, loadable):
    if library == "another CPU's":
        library = b"another CPU's library"
    else:
        (tmp_path / "crash.c").write_text("__attribute__((constructor)) static void crash(void) { __builtin_trap(); }")
        crash = [] if loadable else [str(tmp_path / "crash.c")]
        library = build(tmp_path / "built.so", *crash).read_bytes()
    script = docker_service._INSTALL_NVENC_LIBRARY.replace("/usr/local/lib", f"{tmp_path}/lib").replace(
        "/etc/", f"{tmp_path}/"
    )
    (tmp_path / "ld.so.preload").write_text("/usr/lib/theirs.so")  # no newline at the end

    for _ in range(2):  # a retried exec
        assert (subprocess.run(["sh", "-c", script], input=library).returncode == 0) is loadable

    ours = [f"{tmp_path}/lib/liblium-nvenc.so"] if loadable else []
    assert (tmp_path / "ld.so.preload").read_text().split() == ["/usr/lib/theirs.so", *ours]
    assert [str(path) for path in (tmp_path / "lib").iterdir()] == ours


def test_overlapping_installs_leave_one_preload_entry(tmp_path):
    library = build(tmp_path / "built.so").read_bytes()
    script = docker_service._INSTALL_NVENC_LIBRARY.replace("/usr/local/lib", f"{tmp_path}/lib").replace(
        "/etc/", f"{tmp_path}/"
    )
    script = 'grep() { command grep "$@" || { sleep 0.2; return 1; }; }\n' + script
    with ThreadPoolExecutor(max_workers=2) as pool:
        installs = [pool.submit(subprocess.run, ["sh", "-c", script], input=library, timeout=10) for _ in range(2)]
        assert [install.result().returncode for install in installs] == [0, 0]

    installed = tmp_path / "lib/liblium-nvenc.so"
    assert installed.read_bytes() == library
    assert (tmp_path / "ld.so.preload").read_text().split() == [str(installed)]
