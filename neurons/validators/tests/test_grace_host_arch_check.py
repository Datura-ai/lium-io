"""GraceHostArchCheck: GB200/GB300 are Grace modules, so a node listing one runs on an aarch64 host."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from neurons.validators.src.services.task.checks.grace_host_arch import (
    GraceHostArchCheck,
    parse_nvlink_domain,
)
from neurons.validators.src.services.task.messages import GraceHostArchMessages as Msg

from tests.helpers import build_state
from tests.test_gpu_fingerprint_check import _live_rental

DOMAIN = "4e2b6f0a-9c1d-4e57-8a3b-1f2e3d4c5b6a"
TRAY = f"Completed, {DOMAIN}, 1\n"


async def _run(context_factory, *, gpu_model, machine_arch, rented=None, fabric=None):
    specs = {"machine_arch": machine_arch} if machine_arch else {}
    runner = AsyncMock()
    runner.run.return_value = SimpleNamespace(success=fabric is not None, stdout=fabric or "")
    ctx = context_factory(
        state=build_state(specs=specs, gpu_model=gpu_model, rented_data=rented), runner=runner
    )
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
async def test_grace_gpu_on_other_host_fails_and_delists_idle_node(
    gpu_model, machine_arch, context_factory
):
    result = await _run(context_factory, gpu_model=gpu_model, machine_arch=machine_arch)

    assert (result.passed, result.fatal) == (False, None)
    assert GraceHostArchCheck.fatal is True
    assert result.event.reason_code == Msg.REJECTED.reason
    assert result.updates == {"clear_verified_job_info": True}


@pytest.mark.asyncio
async def test_grace_gpu_on_other_host_under_live_rental_passes(context_factory):
    result = await _run(
        context_factory, gpu_model="NVIDIA GB300", machine_arch="x86_64", rented=_live_rental()
    )

    assert result.passed is True
    assert result.event.reason_code == Msg.REJECTED_WHILE_RENTED.reason
    assert result.updates == {}


@pytest.mark.parametrize(
    ("fabric", "domain"),
    [(TRAY * 4, f"{DOMAIN}:1"), (None, None)],
    ids=["in_a_rack_domain", "no_imex_channel"],
)
@pytest.mark.asyncio
async def test_a_grace_tray_reports_its_nvlink_domain(fabric, domain, context_factory):
    result = await _run(
        context_factory, gpu_model="NVIDIA GB300", machine_arch="aarch64", fabric=fabric
    )

    assert result.passed is True
    assert result.updates["state"].specs == {"machine_arch": "aarch64", "nvlink_domain": domain}


@pytest.mark.parametrize(
    "stdout",
    [
        "",
        TRAY * 3 + f"Completed, {DOMAIN}, 2\n",
        TRAY * 3 + f"In Progress, {DOMAIN}, 1\n",
        "Completed, 00000000-0000-0000-0000-000000000000, 0\n" * 4,
        "[N/A], [N/A], [N/A]\n" * 4,
        "Field \"fabric.state\" is not a valid field to query.\n",
    ],
    ids=["empty", "two_cliques", "one_gpu_not_ready", "no_fabric_manager", "no_fabric", "old_driver"],
)
def test_a_tray_outside_one_nvlink_domain_reports_none(stdout):
    assert parse_nvlink_domain(stdout) is None
