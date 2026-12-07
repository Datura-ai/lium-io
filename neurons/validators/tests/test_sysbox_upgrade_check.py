from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from neurons.validators.src.services.task.checks import sysbox_upgrade
from neurons.validators.src.services.task.checks.sysbox_upgrade import LAUNCH_COMMAND, SysboxUpgradeCheck
from neurons.validators.src.services.task.messages import SysboxUpgradeMessages as Msg

from core.config import settings
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from tests.helpers import build_state
from tests.test_sysbox_required_check import _rented_data

SETUP_SCRIPT = Path(__file__).resolve().parents[2] / "executor" / "nvidia_docker_sysbox_setup.sh"
PINNED = re.search(r'^SYSBOX_VERSION="(.+)"$', SETUP_SCRIPT.read_text(), re.M).group(1)
HOTKEY = "5HotkeyOnTheAllowlist"


def _ssh(stdout: str = "upgrade_launched\n"):
    return SimpleNamespace(run=AsyncMock(return_value=SimpleNamespace(exit_status=0, stdout=stdout, stderr="")))


def _run(context_factory, monkeypatch, ssh, version="0.7.1", mode="all", hotkeys="", rented=False, slot=True):
    monkeypatch.setattr(sysbox_upgrade, "in_slot", lambda uuid: slot)
    monkeypatch.setattr(settings, "SYSBOX_UPGRADE", mode)
    monkeypatch.setattr(settings, "SYSBOX_UPGRADE_HOTKEYS", hotkeys)
    state = build_state(
        specs={"sysbox_version": version},
        rented_data=_rented_data() if rented else RentedExecutorsResponse(executors={}),
    )
    return SysboxUpgradeCheck().run(context_factory(state=state, ssh=ssh, miner_hotkey=HOTKEY))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,hotkeys,slot", [("all", "", True), ("allowlist", f"5Other, {HOTKEY}", False), ("all", HOTKEY, False)]
)
async def test_an_idle_host_on_an_older_sysbox_gets_the_shipped_script_started_as_a_host_unit(
    context_factory, monkeypatch, mode, hotkeys, slot
):
    ssh = _ssh()

    result = await _run(context_factory, monkeypatch, ssh, mode=mode, hotkeys=hotkeys, slot=slot)

    assert (result.passed, result.event.reason_code, result.updates) == (True, Msg.LAUNCHED.reason, {})
    assert ssh.run.await_args.args[0] == LAUNCH_COMMAND
    assert ssh.run.await_args.kwargs["input"] == SETUP_SCRIPT.read_text()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "off", "hotkeys": HOTKEY},
        {"mode": "allowlist", "hotkeys": "5Other"},
        {"rented": True},
        {"mode": "all", "slot": False},
    ],
)
async def test_outside_the_rollout_or_under_a_rental_nothing_is_started(context_factory, monkeypatch, kwargs):
    ssh = _ssh()

    result = await _run(context_factory, monkeypatch, ssh, **kwargs)

    assert (result.passed, result.event.reason_code) == (True, Msg.OUTDATED.reason)
    ssh.run.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [PINNED, f"sysbox-runc v{PINNED}", "9.0.0", "", None])
async def test_a_current_or_unreadable_version_is_left_alone(context_factory, monkeypatch, version):
    ssh = _ssh()

    result = await _run(context_factory, monkeypatch, ssh, version=version)

    assert (result.passed, result.event.reason_code) == (True, Msg.OK.reason)
    ssh.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_refused_start_is_reported_and_keeps_the_score(context_factory, monkeypatch):
    result = await _run(context_factory, monkeypatch, _ssh("upgrade_failed launch\n"))

    assert (result.passed, result.event.reason_code, result.updates) == (True, Msg.LAUNCH_FAILED.reason, {})


@pytest.mark.asyncio
async def test_a_host_that_tried_today_is_not_reported_as_started(context_factory, monkeypatch):
    result = await _run(context_factory, monkeypatch, _ssh("upgrade_skipped attempted_today\n"))

    assert (result.passed, result.event.reason_code) == (True, Msg.OUTDATED.reason)


def test_every_host_has_exactly_one_slot_in_48_hours(monkeypatch):
    hours = []
    for hour in range(0, 48, 2):
        monkeypatch.setattr(sysbox_upgrade.time, "time", lambda hour=hour: 1_800_000_000 + hour * 3600)
        hours.append(sysbox_upgrade.in_slot("executor-123"))

    assert hours.count(True) == 1
