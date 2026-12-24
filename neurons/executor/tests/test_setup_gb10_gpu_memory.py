"""setup_gb10_gpu_memory.sh: a GB10's NVIDIA driver loads without its pool of freed pages."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "setup_gb10_gpu_memory.sh"
OFF = "options nvidia NVreg_EnableSystemMemoryPools=0\n"


@pytest.mark.parametrize(
    "model, before, after",
    [("NVIDIA GB10", None, OFF), ("NVIDIA GB10", "# kept by the provider\n", "# kept by the provider\n"),
     ("NVIDIA H100 PCIe", None, None)],
)
def test_only_a_gb10_gets_the_option_and_an_existing_file_stays(tmp_path, model, before, after):
    host = tmp_path / "proc" / "1" / "root"
    gpu = host / "proc" / "driver" / "nvidia" / "gpus" / "000f:01:00.0"
    gpu.mkdir(parents=True)
    (gpu / "information").write_text(f"Model: \t\t {model}\n")
    conf = host / "etc" / "modprobe.d" / "lium-gb10-gpu-memory.conf"
    conf.parent.mkdir(parents=True)
    if before is not None:
        conf.write_text(before)

    subprocess.run(["bash", str(SCRIPT)], env={**os.environ, "GB10_SYS_ROOT": str(tmp_path)}, check=True)

    assert (conf.read_text() if conf.exists() else None) == after
