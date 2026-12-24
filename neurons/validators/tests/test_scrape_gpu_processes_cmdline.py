"""The scrape reports the command line of GPU processes inside our filler containers only."""

from pathlib import Path

import pytest

from neurons.validators.tests.helpers import build_scrape_namespace

SCRAPE = Path(__file__).resolve().parents[1] / "src" / "miner_jobs" / "machine_scrape.py"


def _scrape(container_name, cmdline_read):
    reads = []

    def run_cmd(cmd):
        if "cmdline" in cmd:
            reads.append(cmd)
            return cmdline_read()
        return "0::/docker/abc\n"

    ns = build_scrape_namespace(SCRAPE, {"get_gpu_processes"}, {"run_cmd": run_cmd})
    [process] = ns["get_gpu_processes"]({7}, [{"each_container_id": "abc", "each_name": container_name}])
    return process, reads


@pytest.mark.parametrize("container_name", ["pod_abc", "executor", None])
def test_a_renter_pod_command_line_is_never_read(container_name):
    process, reads = _scrape(container_name, lambda: "python train.py --api-key SECRET")

    assert reads == []
    assert process["processes_cmdline"] == ""
