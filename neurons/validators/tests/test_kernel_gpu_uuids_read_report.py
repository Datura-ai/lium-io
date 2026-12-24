"""The validator's own kernel GPU read travels in its own report field, kernel_gpu_uuids_read."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
from neurons.validators.src.services.task.result_handler import ResultHandler

from tests.helpers import build_state

# test_protocol_compat puts lium_protocol on sys.path
from tests.test_protocol_compat import _same_wire_view, _validator_parse_validator_message, lium_protocol, recorded

READ = ["GPU-00000000-0000-0000-0000-00000000000a"]


async def _job_result(ctx):
    return await ResultHandler(redis_service=None, dry_run=True).handle_result(
        context=ctx,
        miner_info=SimpleNamespace(miner_hotkey="miner-hotkey", job_batch_id="batch-1"),
        executor_info=ctx.executor,
        verified_job_info={},
        log_text="x",
        success=True,
    )


@pytest.mark.asyncio
async def test_the_cycle_result_carries_the_validators_own_read(context_factory):
    state = build_state(kernel_gpu_uuids=READ, kernel_gpu_uuids_read_attempted=True)

    result = await _job_result(context_factory(state=state))

    assert result.kernel_gpu_uuids_read == READ


@pytest.mark.asyncio
async def test_a_kernel_list_in_the_specs_leaves_the_field_empty(context_factory):
    # the node's document carries a kernel list and the old mark, and this cycle made no kernel read
    state = build_state(specs={"kernel_gpu_uuids": READ, "kernel_gpu_uuids_validator_read": True})

    result = await _job_result(context_factory(state=state))

    assert result.kernel_gpu_uuids_read is None


def test_the_field_reaches_the_wire_the_same_on_both_sides():
    message = copy.deepcopy(
        next(e["message"] for e in recorded("validator_to_backend") if "kernel_gpu_uuids_read" in e["message"])
    )

    ours = lium_protocol.VALIDATOR_MESSAGES.parse_obj(message)
    theirs = _validator_parse_validator_message(message)

    _same_wire_view(message, ours, theirs)
    assert ours.kernel_gpu_uuids_read == theirs.kernel_gpu_uuids_read == READ
