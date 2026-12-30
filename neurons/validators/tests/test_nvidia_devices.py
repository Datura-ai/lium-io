from unittest.mock import AsyncMock

import pytest
from neurons.validators.src.services.nvidia_devices import (
    HOST_PID1_ROOT,
    HOST_PROC_GPU_INFO_CMD,
    LINK_GPUS_CMD,
    SERVER_GPU_INFO_CMD,
    MissingRentedGpuError,
    _query_gpu_nodes_for_uuids,
    _query_shared_nodes,
    build_gpu_docker_config_for_executor,
    build_gpu_flags,
)


NVIDIA_SMI_XML_OUTPUT = """\
<?xml version="1.0" ?>
<nvidia_smi_log>
    <gpu id="00000000:02:00.0">
        <uuid>GPU-aaa</uuid>
        <minor_number>0</minor_number>
    </gpu>
    <gpu id="00000000:03:00.0">
        <uuid>GPU-bbb</uuid>
        <minor_number>1</minor_number>
    </gpu>
</nvidia_smi_log>
"""


class FakeRun:
    def __init__(self, stdout: str = "", stderr: str = "", exit_status: int = 0):
        self.stdout = stdout
        self.stderr = stderr
        self.exit_status = exit_status


def fake_ssh(*responses: FakeRun) -> AsyncMock:
    ssh = AsyncMock()
    ssh.run.side_effect = responses
    return ssh


# ---------------------------- _gpus_flag (pure) ----------------------------


# ---------------------------- _device_flags ----------------------------


# ---------------------------- remote queries ----------------------------


@pytest.mark.asyncio
async def test_partial_rental_nvidia_smi_xml_cannot_replace_empty_proc():
    # the kernel (procfs) list is the truth; the spoofable XML may not supply a missing card
    ssh = fake_ssh(FakeRun(""), FakeRun(NVIDIA_SMI_XML_OUTPUT))
    with pytest.raises(MissingRentedGpuError):
        await _query_gpu_nodes_for_uuids(ssh, ["GPU-bbb"])


@pytest.mark.asyncio
async def test_partial_rental_nvidia_smi_xml_cannot_fill_incomplete_proc():
    ssh = fake_ssh(FakeRun("GPU-aaa, 0\n"), FakeRun(NVIDIA_SMI_XML_OUTPUT))
    with pytest.raises(MissingRentedGpuError):
        await _query_gpu_nodes_for_uuids(ssh, ["GPU-bbb"])


@pytest.mark.asyncio
async def test_partial_rental_unknown_uuid_raises():
    ssh = fake_ssh(FakeRun("GPU-aaa, 0\n"), FakeRun(""))

    with pytest.raises(RuntimeError, match="not present on executor"):
        await _query_gpu_nodes_for_uuids(ssh, ["GPU-bbb"])


@pytest.mark.asyncio
@pytest.mark.parametrize("whole_host", [True, False])
async def test_no_rental_pins_the_on_demand_nvidia_caps_nodes(whole_host):
    # 10 Dec filler bd430202: after a host reboot /dev/nvidia-caps/nvidia-cap2 was gone and dockerd refused to
    # restart the container ("error gathering device information while adding custom device"), so the run hung.
    ssh = fake_ssh(FakeRun(""))
    await _query_shared_nodes(ssh, is_whole_host_rental=whole_host)

    cmd = ssh.run.call_args.args[0]
    assert "/dev/nvidia-caps " not in cmd and "/dev/nvidia-caps/" not in cmd


@pytest.mark.asyncio
async def test_query_shared_nodes_skips_host_wide_nodes_on_a_partial_rental():
    ssh = fake_ssh(FakeRun(""))
    await _query_shared_nodes(ssh, is_whole_host_rental=False)

    cmd = ssh.run.call_args.args[0]
    assert "/dev/nvidia-caps" not in cmd
    assert "/dev/nvidia-caps-imex-channels" not in cmd
    # RDMA cards belong to the host too — see DAH-2571
    assert "/dev/infiniband" not in cmd
    assert "nvswitch" not in cmd and "/dev/nvidia-nvlink" not in cmd


@pytest.mark.asyncio
@pytest.mark.parametrize(("whole_host", "gets_host_wide_nodes"), [(None, True), (True, True), (False, False)])
async def test_the_backend_marking_a_rental_partial_withholds_host_wide_nodes(whole_host, gets_host_wide_nodes):
    # every GPU the host shows is requested, but GPUs off the bus at this create are not shown (protocol 1.18.0)
    ssh = fake_ssh(FakeRun("GPU-aaa, 0\nGPU-bbb, 1\n"), FakeRun(""), FakeRun(""))

    await build_gpu_docker_config_for_executor(ssh, ["GPU-aaa", "GPU-bbb"], whole_host=whole_host)

    shared_nodes_cmd = ssh.run.call_args_list[-1].args[0]
    assert ("/dev/infiniband" in shared_nodes_cmd) is gets_host_wide_nodes


# ---------------------------- build_gpu_flags ----------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(("links_made", "node"), [(True, "/dev/lium-gpu/GPU-bbb"), (False, "/dev/nvidia1")])
async def test_build_gpu_flags_partial_rental(links_made, node):
    ssh = fake_ssh(
        FakeRun("GPU-aaa, 0\nGPU-bbb, 1\n"),
        FakeRun(exit_status=0 if links_made else 1),
        FakeRun("/dev/nvidiactl\n"),
    )
    flags = await build_gpu_flags(ssh, gpu_uuids=["GPU-bbb"])

    assert flags == (
        f'--gpus \'"device=GPU-bbb"\' --device={node} --device=/dev/nvidiactl'
    )
    commands = "\n".join(call.args[0] for call in ssh.run.call_args_list)
    assert "nvidia-smi --query-gpu=uuid,minor_number" not in commands


# ---------------------------- build_gpu_flags fallback ----------------------------




def _shared_nodes_on_fake_host(
    tmp_path, *, switch_pci_addresses: list[str], is_whole_host_rental: bool = True
) -> list[str]:
    # Runs the real shell command against a fake /dev and /proc under tmp_path.
    import subprocess

    from neurons.validators.src.services.nvidia_devices import shared_device_nodes_command

    for node in ("nvidiactl", "nvidia-uvm", "nvidia-nvswitchctl", "nvidia-nvswitch0", "nvidia-nvlink0"):
        (tmp_path / "dev").mkdir(exist_ok=True)
        (tmp_path / "dev" / node).touch()
    switches = tmp_path / "proc" / "driver" / "nvidia-nvswitch" / "devices"
    switches.mkdir(parents=True)
    for pci_address in switch_pci_addresses:
        (switches / pci_address).mkdir()
    command = shared_device_nodes_command(is_whole_host_rental=is_whole_host_rental)
    for root in ("dev", "proc", "sys"):
        command = command.replace(f"/{root}/", f"{tmp_path}/{root}/")
    output = subprocess.run(["sh", "-c", command], capture_output=True, text=True).stdout
    return [line.removeprefix(str(tmp_path)) for line in output.splitlines()]


@pytest.mark.parametrize("verbs", [["uverbs0", "uverbs2"], []])
def test_a_whole_host_gets_only_the_verbs_nodes_its_kernel_lists(tmp_path, verbs):
    (tmp_path / "dev" / "infiniband").mkdir(parents=True)
    for node in ("rdma_cm", "uverbs0", "uverbs1", "uverbs2"):  # copied into the executor when it started
        (tmp_path / "dev" / "infiniband" / node).touch()
    for node in verbs:
        (tmp_path / "sys/class/infiniband_verbs" / node).mkdir(parents=True)

    nodes = _shared_nodes_on_fake_host(tmp_path, switch_pci_addresses=[])

    expected = ["rdma_cm", *verbs] if verbs else []
    assert [node for node in nodes if "infiniband" in node] == [f"/dev/infiniband/{name}" for name in expected]


def test_shared_nodes_skip_nvswitch_nodes_on_a_host_without_nvswitch(tmp_path):
    # DAH-6184: nvidia-modprobe creates /dev/nvidia-nvswitchctl inside the executor container on
    # every host; forwarding it where the host has no switch fails the create in dockerd.
    nodes = _shared_nodes_on_fake_host(tmp_path, switch_pci_addresses=[])

    assert nodes == ["/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-nvlink0"]


def test_shared_nodes_keep_nvswitch_nodes_on_a_host_with_nvswitch(tmp_path):
    nodes = _shared_nodes_on_fake_host(tmp_path, switch_pci_addresses=["0000:05:00.0"])

    assert nodes == [
        "/dev/nvidiactl",
        "/dev/nvidia-uvm",
        "/dev/nvidia-nvswitchctl",
        "/dev/nvidia-nvswitch0",
        "/dev/nvidia-nvlink0",
    ]


def test_a_partial_rental_on_a_switch_host_gets_no_switch_or_nvlink_nodes(tmp_path):
    # the fabric belongs to the whole host: CUDA (NVLS included) needs only the control, uvm and modeset
    # nodes plus its own cards, the set NVIDIA's container runtime injects; Fabric Manager drives the switches
    nodes = _shared_nodes_on_fake_host(
        tmp_path, switch_pci_addresses=["0000:05:00.0"], is_whole_host_rental=False
    )

    assert nodes == ["/dev/nvidiactl", "/dev/nvidia-uvm"]


def test_the_minor_lookup_reads_this_executors_cards_through_pid_1_and_the_container_path_only_when_that_lists_nothing(
    tmp_path,
):
    # DAH-7076: after a reset the executor's own bind of the card points at the deleted entry; the host's entry
    # at the bind's name (the PCI bus id) is the card's current one, and a neighbour's card on the host is not ours
    import subprocess

    gpus = "/proc/driver/nvidia/gpus"
    host_root, container = tmp_path / "host", tmp_path / "container" / "gpus"
    cmd = HOST_PROC_GPU_INFO_CMD.replace(HOST_PID1_ROOT, str(host_root)).replace(gpus, str(container))
    assert HOST_PID1_ROOT not in cmd and gpus not in cmd  # both paths were redirected
    host = host_root / str(container).lstrip("/")  # PID 1's root seen at the container's own path names

    def card(root, bus, uuid, minor):
        (root / bus).mkdir(parents=True)
        (root / bus / "information").write_text(f"Model: X\nGPU UUID: {uuid}\nDevice Minor: {minor}\n")

    def run(cmd=cmd):
        res = subprocess.run(["sh", "-c", cmd], capture_output=True, text=True, check=False)
        return res.returncode, res.stdout

    card(container, "0000:01:00.0", "GPU-old", 0)  # the container's stale view of its one card
    assert run() == (0, "GPU-old, 0\n")
    card(host, "0000:01:00.0", "GPU-aaa", 0)
    card(host, "0000:02:00.0", "GPU-bbb", 1)  # another executor's card on the same host
    assert run() == (0, "GPU-aaa, 0\n")
    # the lowest UUID of the server is looked for among all its cards
    server_cmd = SERVER_GPU_INFO_CMD.replace(HOST_PID1_ROOT, str(host_root)).replace(gpus, str(container))
    assert run(server_cmd) == (0, "GPU-aaa, 0\nGPU-bbb, 1\n")


@pytest.mark.parametrize("own_pid_namespace", [False, True])
def test_the_gpu_links_follow_the_numbers_after_a_reboot(tmp_path, own_pid_namespace):
    import subprocess

    gpus, host_root = tmp_path / "gpus", tmp_path / "host"
    (host_root / "dev").mkdir(parents=True)
    (tmp_path / "container_ns").touch()
    (tmp_path / "host_ns").touch()
    cmd = (
        LINK_GPUS_CMD.replace(HOST_PID1_ROOT, str(host_root))
        .replace("/proc/driver/nvidia/gpus", str(gpus))
        .replace("/proc/1/ns/mnt", str(tmp_path / ("container_ns" if own_pid_namespace else "host_ns")))
        .replace("/proc/self/ns/mnt", str(tmp_path / "container_ns"))
    )

    def links_with(numbers):
        for uuid, minor in numbers.items():
            for root in (gpus, host_root / str(gpus).lstrip("/")):  # the executor's cards, then the host's rows
                (root / uuid).mkdir(parents=True, exist_ok=True)
                (root / uuid / "information").write_text(f"GPU UUID: {uuid}\nDevice Minor: {minor}\n")
        res = subprocess.run(["sh", "-c", cmd], capture_output=True, text=True, check=False)
        links = host_root / "dev" / "lium-gpu"
        return res.returncode, {p.name: str(p.readlink()) for p in links.iterdir()} if links.exists() else {}

    if own_pid_namespace:
        assert links_with({"GPU-aaa": 0}) == (1, {})
        return
    assert links_with({"GPU-aaa": 0, "GPU-bbb": 1}) == (0, {"GPU-aaa": "/dev/nvidia0", "GPU-bbb": "/dev/nvidia1"})
    assert links_with({"GPU-aaa": 1, "GPU-bbb": 0}) == (0, {"GPU-aaa": "/dev/nvidia1", "GPU-bbb": "/dev/nvidia0"})
