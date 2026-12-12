import asyncio
from types import SimpleNamespace

import pytest

from neurons.validators.src.services.nvidia_devices import read_kernel_gpu_view


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "exit_status", "read_failed"),
    [(asyncio.TimeoutError(), 1, True), (None, None, True), (None, 1, False)],
)
async def test_only_our_own_failed_read_is_marked_read_failed(error, exit_status, read_failed):
    """A timeout or a channel closed with no exit status is the validator's read failing;
    a non-zero exit is the node's own command."""

    async def run(cmd, *args, **kwargs):
        if error is not None:
            raise error
        return SimpleNamespace(exit_status=exit_status, stdout="", stderr="")

    view = await read_kernel_gpu_view(SimpleNamespace(run=run))
    assert view.uuids is None
    assert view.read_failed is read_failed
