from __future__ import annotations

import subprocess

import pytest
from services.task.availability import AvailabilityErrorCode
from services.task.checks.system_disk import READ_COMMAND, SystemDiskCheck, system_disk_fault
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
async def test_a_failed_system_disk_hides_the_node_and_keeps_the_rental(rented):
    result = await SystemDiskCheck().run(_ctx(_ssh(0, "cat: x: Input/output error\n" + HEALTHY), rented=rented))

    assert result.passed is False and result.fatal is not rented
    assert result.event.reason_code == AvailabilityErrorCode.SYSTEM_DISK_FAILED
    assert result.event.is_availability_error


@pytest.mark.asyncio
async def test_a_healthy_disk_passes():
    result = await SystemDiskCheck().run(_ctx(_ssh(0, HEALTHY)))

    assert result.passed is True and result.event.reason_code == "SYSTEM_DISK_OK"


def test_the_command_answers_on_a_working_host():
    done = subprocess.run(["sh", "-c", READ_COMMAND], capture_output=True, text=True, timeout=10)

    assert system_disk_fault(done.stdout) is None


@pytest.mark.parametrize("fast_path", [False, True])
def test_it_runs_before_the_scrape_that_ends_the_cycle(fast_path):
    names = [type(check).__name__ for check in PipelineFactory.build_checks(fast_path=fast_path)]

    assert names.index("SystemDiskCheck") < names.index("MachineSpecScrapeCheck")
