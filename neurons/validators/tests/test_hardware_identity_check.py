"""DAH-4547 - HardwareIdentityCheck: DMI overlay, an NVML GPU the kernel does not list, DMI drift."""
from types import SimpleNamespace

import pytest
from neurons.validators.src.services.task.checks.hardware_identity import (
    DMI_ID_PATH,
    HW_ID_BOOT_FS_SEPARATOR,
    HW_ID_BOOT_SEPARATOR,
    HW_ID_BOOT_VALUE_SEPARATOR,
    HW_ID_FS_SEPARATOR,
    HW_ID_VALUES_SEPARATOR,
    HardwareIdentityCheck,
)

from tests.helpers import build_services, build_state, default_executor

SYSFS_ROW = f"{DMI_ID_PATH}/product_uuid sysfs\n{DMI_ID_PATH}/product_uuid|regular file\n"
SYS_MOUNT = "25 20 0:22 / /sys ro,nosuid - sysfs sysfs ro\n"
PROC_MOUNT = "30 20 0:5 / /proc rw,nosuid - proc proc rw\n"
PROC_FILE = "proc\nregular empty file\n"
B1, B2, B3 = (f"{n}1234567-89ab-cdef-0123-456789abcdef" for n in "123")


def _ctx(
    context_factory,
    *,
    stdout,
    kernel=("GPU-a",),
    reported="GPU-a",
    redis=None,
    rented_data=None,
    executor=None,
    gpu_identity=None,
    kernel_minors=None,
    kernel_pcis=None,
    kernel_read_failed=False,
):
    async def run(cmd, *args, **kwargs):
        return SimpleNamespace(exit_status=0, stdout=stdout, stderr="")

    state = build_state(
        gpu_uuids=reported,
        kernel_gpu_uuids=list(kernel) if kernel is not None else None,
        kernel_gpu_uuids_read_attempted=True,
        kernel_gpu_read_failed=kernel_read_failed,
        kernel_gpu_minors=kernel_minors,
        kernel_gpu_pcis=kernel_pcis,
        gpu_identity=gpu_identity,
        rented_data=rented_data,
    )
    services = build_services(redis=redis) if redis is not None else build_services()
    return context_factory(
        state=state, ssh=SimpleNamespace(run=run), services=services, executor=executor or default_executor()
    )


def _boot(boot, boot_mounts=PROC_MOUNT, boot_file=PROC_FILE):
    return f"\n{boot_mounts}{HW_ID_BOOT_FS_SEPARATOR}\n{boot_file}{HW_ID_BOOT_VALUE_SEPARATOR}\n{boot}\n"


def _stdout(mounts=SYS_MOUNT, rows=SYSFS_ROW, values="uuid-1|serial-1|", boot=None, **boot_layout):
    out = f"{mounts}{HW_ID_FS_SEPARATOR}\n{rows}{HW_ID_VALUES_SEPARATOR}\n{values}"
    return out if boot is None else f"{out}\n{HW_ID_BOOT_SEPARATOR}{_boot(boot, **boot_layout)}"


async def _run(ctx):
    return await HardwareIdentityCheck().run(ctx)


@pytest.mark.asyncio
async def test_nvml_gpu_missing_from_kernel_fails(context_factory):
    result = await _run(_ctx(context_factory, stdout=_stdout(), kernel=("GPU-b",)))
    assert result.passed is False
    assert result.event.what_we_saw["findings"] == ["gpu_sources_disagree"]


async def _seen(context_factory, redis, dmi, boot, **boot_layout):
    """One check of the node with this DMI identity and boot id; True when it passed."""
    ctx = _ctx(context_factory, stdout=_stdout(values=dmi, boot=boot, **boot_layout), redis=redis)
    return (await _run(ctx)).passed


@pytest.fixture
def redis():
    return build_services().redis


A, B = "uuid-1|serial-1|", "uuid-2|serial-1|"


@pytest.mark.asyncio
async def test_a_return_to_an_earlier_identity_holds_the_node_through_the_checks_after_it(context_factory, redis):
    """A second machine answered for one check, then the first came back (26-27 Nov 2026); every
    check after the return passed again and re-listed it. A return to an identity already seen holds the node."""
    assert await _seen(context_factory, redis, A, B1)
    assert await _seen(context_factory, redis, B, B1) is False
    assert await _seen(context_factory, redis, A, B1) is False

    ctx = _ctx(context_factory, stdout=_stdout(values=A, boot=B1), redis=redis)
    result = await _run(ctx)
    assert result.passed is False
    assert result.event.what_we_saw["findings"] == ["machines_alternate_behind_node"]
    assert result.event.what_we_saw["alternation_hold"]["since"] > 0
