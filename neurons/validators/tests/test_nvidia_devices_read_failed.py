import asyncio
from types import SimpleNamespace

import pytest

from neurons.validators.src.services.nvidia_devices import read_kernel_gpu_view


@pytest.mark.asyncio
@pytest.mark.parametrize(("error", "read_failed"), [(asyncio.TimeoutError(), True), (None, False)])
async def test_only_our_own_failed_read_is_marked_read_failed(error, read_failed):
    """A timeout is the validator's read failing; a non-zero exit is the node's own command."""

    async def run(cmd, *args, **kwargs):
        if error is not None:
            raise error
        return SimpleNamespace(exit_status=1, stdout="", stderr="")

    view = await read_kernel_gpu_view(SimpleNamespace(run=run))
    assert view.uuids is None
    assert view.read_failed is read_failed
