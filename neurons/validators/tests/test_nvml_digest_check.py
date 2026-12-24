from unittest.mock import AsyncMock, MagicMock

import pytest
from neurons.validators.src.services.task.checks.nvml_digest import NvmlDigestCheck
from neurons.validators.src.services.task.messages import NvmlDigestMessages as Msg

from tests.helpers import build_context_config, build_services, build_state

KNOWN = "535.183.01"
GOOD = "58fc46eefa8ebb265293556951a75a39:67185f510159acdc8f38b768b059bfb0f3ec5869baaffd1dc1c949e52012b18f"
OTHER = "e3795cab4c63f3974e2c5c3f98539680:0d5d550ebfae598379af36c4a49c1e3f63f44d0ab1efa69d6a205d7909ee0856"


def _ssh(stdout="", exit_status=0, raises=None):
    ssh = AsyncMock()
    ssh.run = AsyncMock(side_effect=raises) if raises else AsyncMock(
        return_value=MagicMock(exit_status=exit_status, stdout=stdout, stderr="")
    )
    return ssh


def _read(digest, size=1854672):
    """The node's answer to a complete read of a library with this digest."""
    return _ssh(f"DIGEST {digest} {size}\n")


def _ctx(context_factory, driver, ssh, scrape="", digest_map=None, arch=None, services=None, invalid=None):
    specs = {"gpu": {"driver": driver}, "md5_checksums": {"libnvidia_ml": scrape}}
    if arch is not None:
        specs["machine_arch"] = arch
    config = build_context_config(nvml_digest_map=digest_map, nvml_invalid_drivers=invalid or [])
    return context_factory(
        config=config, state=build_state(specs=specs), ssh=ssh, services=services or build_services()
    )


@pytest.mark.asyncio
async def test_a_mismatch_a_complete_read_confirms_resets_at_once(context_factory):
    ctx = _ctx(context_factory, KNOWN, _read(OTHER), scrape=OTHER, digest_map={KNOWN: GOOD})

    result = await NvmlDigestCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.DIGEST_MISMATCH.reason
    assert result.updates["clear_verified_job_info"] is True
    assert result.event.what_we_saw["read_md5"] == OTHER
    assert ctx.ssh.run.await_count == 1
