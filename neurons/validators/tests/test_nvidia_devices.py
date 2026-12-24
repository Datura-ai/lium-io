from unittest.mock import AsyncMock

import pytest
from neurons.validators.src.services.nvidia_devices import (
    build_gpu_flags,
)


class FakeRun:
    def __init__(self, stdout: str = "", stderr: str = "", exit_status: int = 0):
        self.stdout = stdout
        self.stderr = stderr
        self.exit_status = exit_status


def fake_ssh(*responses: FakeRun) -> AsyncMock:
    ssh = AsyncMock()
    ssh.run.side_effect = responses
    return ssh


@pytest.mark.asyncio
async def test_build_gpu_flags_partial_rental():
    ssh = fake_ssh(
        FakeRun("GPU-aaa, 0\nGPU-bbb, 1\n"),
        FakeRun("/dev/nvidiactl\n"),
    )
    flags = await build_gpu_flags(ssh, gpu_uuids=["GPU-bbb"])

    assert flags == (
        '--gpus \'"device=GPU-bbb"\' --device=/dev/nvidia1 --device=/dev/nvidiactl'
    )
    commands = "\n".join(call.args[0] for call in ssh.run.call_args_list)
    assert "nvidia-smi --query-gpu=uuid,minor_number" not in commands


def _shared_nodes_on_fake_host(
    tmp_path, *, switch_pci_addresses: list[str], is_whole_host_rental: bool = True
) -> list[str]:
    # Runs the real shell command against a fake /dev and /proc under tmp_path.
    import subprocess

    from neurons.validators.src.services.nvidia_devices import (
        shared_device_nodes_command,
    )

    for node in ("nvidiactl", "nvidia-uvm", "nvidia-nvswitchctl", "nvidia-nvswitch0", "nvidia-nvlink0"):
        (tmp_path / "dev").mkdir(exist_ok=True)
        (tmp_path / "dev" / node).touch()
    switches = tmp_path / "proc" / "driver" / "nvidia-nvswitch" / "devices"
    switches.mkdir(parents=True)
    for pci_address in switch_pci_addresses:
        (switches / pci_address).mkdir()
    command = shared_device_nodes_command(is_whole_host_rental=is_whole_host_rental)
    command = command.replace("/dev/", f"{tmp_path}/dev/").replace("/proc/", f"{tmp_path}/proc/")
    output = subprocess.run(["sh", "-c", command], capture_output=True, text=True).stdout
    return [line.removeprefix(str(tmp_path)) for line in output.splitlines()]


def test_a_partial_rental_on_a_switch_host_gets_no_switch_or_nvlink_nodes(tmp_path):
    # the fabric belongs to the whole host: CUDA (NVLS included) needs only the control, uvm and modeset
    # nodes plus its own cards, the set NVIDIA's container runtime injects; Fabric Manager drives the switches
    nodes = _shared_nodes_on_fake_host(
        tmp_path, switch_pci_addresses=["0000:05:00.0"], is_whole_host_rental=False
    )

    assert nodes == ["/dev/nvidiactl", "/dev/nvidia-uvm"]
