"""setup_gb10_gpu_memory.sh: a GB10's NVIDIA driver loads without its pool of freed pages."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "setup_gb10_gpu_memory.sh"
OFF = "options nvidia NVreg_EnableSystemMemoryPools=0\n"


@pytest.mark.parametrize(
    "machine, model, before, after",
    [("aarch64", "NVIDIA GB10", None, OFF),
     ("aarch64", "NVIDIA GB10", "# kept by the provider\n", "# kept by the provider\n"),
     ("aarch64", "NVIDIA GH200 480GB", None, None),
     ("x86_64", "NVIDIA GB10", None, None)],  # the GPU files are not read there
)
def test_only_a_gb10_gets_the_option_and_an_existing_file_stays(tmp_path, machine, model, before, after):
    host = tmp_path / "proc" / "1" / "root"
    gpu = host / "proc" / "driver" / "nvidia" / "gpus" / "000f:01:00.0"
    gpu.mkdir(parents=True)
    (gpu / "information").write_text(f"Model: \t\t {model}\n")
    conf = host / "etc" / "modprobe.d" / "lium-gb10-gpu-memory.conf"
    conf.parent.mkdir(parents=True)
    if before is not None:
        conf.write_text(before)

    uname = tmp_path / "bin" / "uname"
    uname.parent.mkdir()
    uname.write_text(f"#!/bin/sh\necho {machine}\n")
    uname.chmod(0o755)

    env = {**os.environ, "GB10_SYS_ROOT": str(tmp_path), "PATH": f"{uname.parent}:{os.environ['PATH']}"}
    subprocess.run(["bash", str(SCRIPT)], env=env, check=True)

    assert (conf.read_text() if conf.exists() else None) == after


def test_the_setup_does_not_hold_back_the_executor_start():
    # a read of a hung GPU's files may never return
    line = next(line for line in (SCRIPT.parent / "run.sh").read_text().splitlines() if SCRIPT.name in line)

    assert line.startswith("(timeout ") and line.endswith("&")
