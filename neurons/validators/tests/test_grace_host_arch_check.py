"""GraceHostArchCheck: GB200/GB300 are Grace modules, so a node listing one runs on an aarch64 host.

RED→GREEN: before the check, an x86 node reporting "NVIDIA GB300" passed every GPU check, since the
GPU die is the same as on B300 and only the host differs.
"""

from __future__ import annotations

import pytest
from neurons.validators.src.services.task.checks.grace_host_arch import GraceHostArchCheck
from neurons.validators.src.services.task.messages import GraceHostArchMessages as Msg

from tests.helpers import build_state
from tests.test_gpu_fingerprint_check import _live_rental


async def _run(context_factory, *, gpu_model, machine_arch, rented=None):
    specs = {"machine_arch": machine_arch} if machine_arch else {}
    ctx = context_factory(state=build_state(specs=specs, gpu_model=gpu_model, rented_data=rented))
    return await GraceHostArchCheck().run(ctx)


@pytest.mark.parametrize(
    ("gpu_model", "machine_arch"),
    [
        ("NVIDIA GB300", "aarch64"),
        ("NVIDIA GB200", "aarch64"),
        ("NVIDIA B300 SXM6 PC", "x86_64"),
        ("NVIDIA B200", "x86_64"),
        ("NVIDIA H100 80GB HBM3", None),
    ],
)
@pytest.mark.asyncio
async def test_matching_host_passes(gpu_model, machine_arch, context_factory):
    result = await _run(context_factory, gpu_model=gpu_model, machine_arch=machine_arch)

    assert result.passed is True
    assert result.event.reason_code == Msg.OK.reason


@pytest.mark.parametrize(
    ("gpu_model", "machine_arch"),
    [
        ("NVIDIA GB300", "x86_64"),
        ("NVIDIA GB200", "x86_64"),
        ("NVIDIA GB300", None),
    ],
)
@pytest.mark.asyncio
async def test_grace_gpu_on_other_host_fails_idle_node_fatally(
    gpu_model, machine_arch, context_factory
):
    result = await _run(context_factory, gpu_model=gpu_model, machine_arch=machine_arch)

    assert (result.passed, result.fatal) == (False, None)
    assert GraceHostArchCheck.fatal is True
    assert result.event.reason_code == Msg.REJECTED.reason


@pytest.mark.asyncio
async def test_grace_gpu_on_other_host_under_live_rental_passes(context_factory):
    result = await _run(
        context_factory, gpu_model="NVIDIA GB300", machine_arch="x86_64", rented=_live_rental()
    )

    assert result.passed is True
    assert result.event.reason_code == Msg.REJECTED_WHILE_RENTED.reason
