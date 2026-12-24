"""GpuKernelCountCheck: the reported GPU list against the kernel's list.

The reported count and UUIDs come from the scrape. /proc/driver/nvidia/gpus is the kernel's own
inventory. A kernel list that is present and shorter than the reported GPU count is a mismatch:
logged every cycle and failing the validation.
A missing kernel list is never a failure.
"""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from core.config import settings
from neurons.validators.src.services.task.checks.gpu_kernel_count import (
    GpuKernelCountCheck,
)
from neurons.validators.src.services.task.messages import GpuKernelCountMessages as Msg
from neurons.validators.src.services.task.pipeline import Pipeline
from services.nvidia_devices import (
    HOST_ALL_CARDS_SEPARATOR,
    HOST_CONTAINER_FILES_SEPARATOR,
    HOST_CONTAINER_MOUNTS_SEPARATOR,
    HOST_KERNEL_GPU_VIEW_CMD,
    HOST_PID1_ROOT,
    HOST_PROC_GPU_INFO_CMD,
    KERNEL_GPU_FS_SEPARATOR,
    KERNEL_GPU_VIEW_SEPARATOR,
)

from tests.helpers import build_state

REAL = [f"GPU-0000000{i}-5281-aabc-1a90-c91764f90d1{i}" for i in range(8)]
# Further reported cards; most tests leave them off the kernel list.
OTHER_CARDS = [f"GPU-1111111{i}-d04f-4862-{v}c7d-95b6f13e8c4{i}" for i, v in enumerate("89ab89a")]


class _Sink:
    async def emit(self, event) -> None:
        pass


def _host_stdout(uuids, *, own=None, mounts=(), fstype="proc", kind="regular empty file", container_mounts=()):
    """What HOST_KERNEL_GPU_VIEW_CMD prints: PID 1's mounts, the stat rows, the UUID rows of this executor's cards
    (`own`, default every card), the host's whole list, then the container's own mounts (no file rows)."""
    files = [
        f"{HOST_PID1_ROOT}/proc/driver/nvidia/gpus/0000:00:{i + 7:02x}.0/information"
        for i in range(len(uuids))
    ]
    return "\n".join(
        [
            *mounts,
            KERNEL_GPU_FS_SEPARATOR,
            *(f"{path} {fstype}" for path in files),
            *(f"{path}|{kind}" for path in files),
            KERNEL_GPU_VIEW_SEPARATOR,
            *(
                f"{gpu_uuid}, {uuids.index(gpu_uuid)}"
                for gpu_uuid in (uuids if own is None else own)
            ),
            HOST_ALL_CARDS_SEPARATOR,
            *(f"{gpu_uuid}, {i}" for i, gpu_uuid in enumerate(uuids)),
            HOST_CONTAINER_MOUNTS_SEPARATOR,
            *container_mounts,
            HOST_CONTAINER_FILES_SEPARATOR,
        ]
    )


NO_HOST_VIEW = _host_stdout([])


def _ctx(
    context_factory,
    *,
    reported,
    kernel,
    read_attempted=True,
    count=None,
    host=NO_HOST_VIEW,
    attachable=None,
):
    """`host` is the stdout of the host-view read, or an exception that read raises. `attachable` lists the
    cards the create step's kernel lookup finds (None: the test expects no such read)."""
    specs = {"gpu": {"count": len(reported) if count is None else count}}

    async def run(command, *args, **kwargs):
        if command == HOST_PROC_GPU_INFO_CMD and attachable is not None:
            rows = "\n".join(f"{gpu_uuid}, {i}" for i, gpu_uuid in enumerate(attachable))
            return SimpleNamespace(exit_status=0, stdout=rows, stderr="")
        if command != HOST_KERNEL_GPU_VIEW_CMD:
            raise AssertionError("the kernel list is read once per cycle")
        if isinstance(host, BaseException):
            raise host
        return SimpleNamespace(exit_status=0, stdout=host, stderr="")

    ssh = MagicMock()
    ssh.run = AsyncMock(side_effect=run)
    return context_factory(
        state=build_state(
            specs=specs,
            gpu_count=len(reported) if count is None else count,
            gpu_uuids=",".join(reported),
            kernel_gpu_uuids=kernel,
            kernel_gpu_uuids_read_attempted=read_attempted,
        ),
        ssh=ssh,
    )


@pytest.fixture
def check_enabled(monkeypatch):
    monkeypatch.setattr(settings, "GPU_KERNEL_COUNT_CHECK_ENABLED", True)


@pytest.mark.asyncio
async def test_kernel_one_reported_eight_fails_the_validation(
    context_factory, check_enabled
):
    ctx = _ctx(context_factory, reported=[REAL[0], *OTHER_CARDS], kernel=[REAL[0]])

    result = await GpuKernelCountCheck().run(ctx)
    ok, events, _ = await Pipeline([GpuKernelCountCheck()], _Sink()).run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.COUNT_MISMATCH.reason
    assert result.event.severity == "error"
    assert result.event.what_we_saw["would_fail"] is True
    assert ok is False
    assert events[-1].what_we_saw["steps_failed"] == GpuKernelCountCheck.check_id
