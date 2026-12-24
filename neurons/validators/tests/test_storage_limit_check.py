"""StorageLimitCheck: a node whose Docker cannot cap a container's disk gets a warning (18 Oct 2026, serdkey node 4837fec9)."""

from __future__ import annotations

import pytest
from neurons.validators.tests.helpers import build_state
from services.task.checks.rented_machine import TenantEnforcementCheck
from services.task.checks.storage_limit import StorageLimitCheck
from services.task.messages import StorageLimitMessages as Msg
from services.task.pipeline_factory import PipelineFactory


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("specs", "reason", "detail"),
    [
        ({"storage_limit_supported": True}, Msg.OK.reason, None),
        (
            {"storage_limit_supported": False, "storage_limit_scrape_error": "pquota missing"},
            Msg.MISSING.reason,
            "pquota missing",
        ),
        ({}, Msg.MISSING.reason, None),
    ],
)
async def test_a_node_without_the_limit_only_warns(context_factory, specs, reason, detail):
    result = await StorageLimitCheck().run(context_factory(state=build_state(specs=specs)))

    assert result.passed is True
    assert result.event.reason_code == reason
    assert (result.event.what_we_saw or {}).get("detail") == detail
    assert not result.updates


@pytest.mark.parametrize(
    "build",
    [
        PipelineFactory.build_checks,
        PipelineFactory.build_fast_path_checks,
        PipelineFactory.build_dry_run_checks,
    ],
)
def test_the_check_runs_before_the_rented_halt_in_every_pipeline(build):
    ids = [check.check_id for check in build()]

    assert ids.index(StorageLimitCheck.check_id) < ids.index(TenantEnforcementCheck.check_id)
