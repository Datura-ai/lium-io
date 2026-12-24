from __future__ import annotations

import logging
import subprocess

import pytest
from services.task.availability import AvailabilityErrorCode
from services.task.checks.system_disk import (
    COUNT_KERNEL_IO_ERRORS,
    READ_COMMAND,
    SystemDiskCheck,
    kernel_io_errors,
    system_disk_fault,
)
from services.task.pipeline import LoggerSink, Pipeline
from services.task.pipeline_factory import PipelineFactory

from tests.test_host_ip_forward_check import _ctx, _ssh

HEALTHY = "/dev/vda1 / ext4 rw,relatime,discard,errors=remount-ro 0 0\n"


@pytest.mark.parametrize(
    ("answer", "fault"),
    [
        (HEALTHY, None),
        ("cat: /proc/1/root/etc/hosts: Input/output error\n" + HEALTHY, "io_error"),
        ("/dev/vda1 / ext4 ro,relatime,errors=remount-ro 0 0\n", "read_only"),
        ("/dev/vda1 / ext4 rw,relatime,emergency_ro 0 0\n", "read_only"),
        # read-only on purpose, an unreadable file, no answer
        ("composefs / overlay ro,relatime 0 0\n", None),
        ("cat: /proc/1/root/etc/hosts: Permission denied\n" + HEALTHY, None),
        ("", None),
    ],
)
def test_only_a_failed_disk_is_a_fault(answer, fault):
    assert system_disk_fault(answer) == fault


@pytest.mark.asyncio
@pytest.mark.parametrize("rented", [False, True])
async def test_a_failed_system_disk_ends_the_run_and_turns_a_rented_node_inactive(rented):
    ctx = _ctx(_ssh(0, "cat: x: Input/output error\n" + HEALTHY), rented=rented)

    ok, events, ctx = await Pipeline([SystemDiskCheck()], LoggerSink(logging.getLogger("test"))).run(ctx)

    assert ok is False
    assert events[-1].reason_code == AvailabilityErrorCode.SYSTEM_DISK_FAILED
    assert events[-1].is_availability_error
    assert ctx.clear_verified_job_info is rented and ctx.clear_verified_job_unrented_only is False
    if rented:
        assert ctx.clear_verified_job_evidence["reason_code"] == "SYSTEM_DISK_FAILED"


@pytest.mark.asyncio
async def test_kernel_errors_alone_are_only_recorded():
    result = await SystemDiskCheck().run(_ctx(_ssh(0, HEALTHY + "kernel_io_errors=7\n"), rented=True))

    assert result.passed is True and result.updates == {}
    assert result.event.reason_code == "SYSTEM_DISK_OK"
    assert result.event.what_we_saw["kernel_io_errors"] == 7


def test_only_errors_of_the_system_disk_are_counted(tmp_path):
    dmesg = tmp_path / "dmesg"
    dmesg.write_text(
        "#!/bin/sh\ncat <<'E'\n"
        "[ 1.0] blk_update_request: I/O error, dev sda, sector 8 op 0x0:(READ)\n"
        "[ 2.0] Buffer I/O error on dev sda1, logical block 1, async page read\n"
        "[ 3.0] critical medium error, dev sda, sector 8\n"
        "[ 4.0] I/O error, dev sdab, sector 8\n"
        "[ 5.0] sda: detected capacity change\nE\n"
    )
    dmesg.chmod(0o755)
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin"}

    def count(devices: str) -> int | None:
        command = f'dv="{devices}"; {COUNT_KERNEL_IO_ERRORS}'
        return kernel_io_errors(subprocess.run(["sh", "-c", command], capture_output=True, text=True, env=env).stdout)

    assert count(" sda1 sda") == 3
    assert count(" nvme0n1") == 0
    assert count("") is None


def test_the_command_answers_on_a_working_host():
    done = subprocess.run(["sh", "-c", READ_COMMAND], capture_output=True, text=True, timeout=10)

    assert system_disk_fault(done.stdout) is None


@pytest.mark.parametrize("fast_path", [False, True])
def test_it_runs_before_the_scrape_that_ends_the_cycle(fast_path):
    names = [type(check).__name__ for check in PipelineFactory.build_checks(fast_path=fast_path)]

    assert names.index("SystemDiskCheck") < names.index("MachineSpecScrapeCheck")
