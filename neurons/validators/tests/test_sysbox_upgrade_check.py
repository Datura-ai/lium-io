from __future__ import annotations

import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from neurons.validators.src.services.task.checks import sysbox_upgrade
from neurons.validators.src.services.task.checks.sysbox_upgrade import (
    LAUNCH_COMMAND,
    PRECHECK_COMMAND,
    SysboxUpgradeCheck,
)
from neurons.validators.src.services.task.messages import SysboxUpgradeMessages as Msg

from core.config import settings
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from tests.helpers import build_state
from tests.test_sysbox_required_check import _rented_data

SETUP_SCRIPT = Path(__file__).resolve().parents[2] / "executor" / "nvidia_docker_sysbox_setup.sh"
PINNED = re.search(r'^SYSBOX_VERSION="(.+)"$', SETUP_SCRIPT.read_text(), re.M).group(1)
HOTKEY = "5HotkeyOnTheAllowlist"


def _ssh(*stdouts: str):
    """One answer per ssh.run call: the precheck, then the launch."""
    stdouts = stdouts or ("last_outcome\nupgrade_ready\n", "upgrade_launched\n")
    answers = [SimpleNamespace(exit_status=0, stdout=out, stderr="") for out in stdouts]
    return SimpleNamespace(run=AsyncMock(side_effect=answers))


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
    precheck, launch = ssh.run.await_args_list
    assert (precheck.args[0], "input" in precheck.kwargs) == (PRECHECK_COMMAND, False)
    assert launch.args[0] == LAUNCH_COMMAND
    assert launch.kwargs["input"] == SETUP_SCRIPT.read_text()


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
    result = await _run(context_factory, monkeypatch, _ssh("upgrade_ready\n", "upgrade_failed launch\n"))

    assert (result.passed, result.event.reason_code, result.updates) == (True, Msg.LAUNCH_FAILED.reason, {})


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["upgrade_skipped attempted_today", "upgrade_skipped no_nsenter"])
async def test_a_host_that_will_not_run_the_script_is_reported_skipped_and_never_sent_it(
    context_factory, monkeypatch, answer
):
    ssh = _ssh(f"last_outcome\n{answer}\n")

    result = await _run(context_factory, monkeypatch, ssh)

    assert (result.passed, result.event.reason_code) == (True, Msg.OUTDATED.reason)
    assert [("input" in c.kwargs) for c in ssh.run.await_args_list] == [False]


@pytest.mark.asyncio
async def test_the_last_unattended_runs_outcome_line_reaches_the_event(context_factory, monkeypatch):
    ssh = _ssh("last_outcome 0.7.2 1765000000 rc=1 step=4 Docker failed\x1b[0m\nupgrade_skipped attempted_today\n")

    result = await _run(context_factory, monkeypatch, ssh)

    assert result.event.what_we_saw["last_outcome"] == "0.7.2 1765000000 rc=1 step=4 Docker failed?[0m"


def _launch_on_a_host_running(images: str, tmp_path: Path) -> tuple[str, bool]:
    """The launch command's answer on a host whose running containers were made from `images`, and whether the
    upgrade unit started."""
    stubs = {
        "nsenter": 'while [ "$1" != "--" ]; do shift; done; shift; exec "$@"',
        "docker": f"if [ \"$1\" = ps ]; then echo c1 c2; else printf '%s\\n' {images}; fi",
        "find": "true",
        "mkdir": "true",
        "mv": "true",
        "systemd-run": f"touch {tmp_path}/unit_started",
    }
    for name, body in stubs.items():
        stub = tmp_path / name
        stub.write_text(f"#!/bin/sh\n{body}\n")
        stub.chmod(0o755)
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin"}
    answer = subprocess.run(["sh", "-c", PRECHECK_COMMAND], capture_output=True, text=True, env=env).stdout
    answer = answer.strip().splitlines()[-1]
    if answer == "upgrade_ready":
        command = LAUNCH_COMMAND.replace(sysbox_upgrade.HOST_SCRIPT, f"{tmp_path}/sysbox-upgrade.sh")
        answer = subprocess.run(["sh", "-c", command], input="script", capture_output=True, text=True, env=env)
        answer = answer.stdout.strip()
    return answer, (tmp_path / "unit_started").exists()


def test_a_host_that_runs_an_engy_container_is_not_upgraded(tmp_path):
    """The upgrade kills a running Engy container, and that container cannot start again."""
    answer = _launch_on_a_host_running("ghcr.io/hanlinai/engy-golden-serve:prod daturaai/pytorch:latest", tmp_path)

    assert answer == ("upgrade_skipped engy_container_runs", False)


def test_a_host_with_no_engy_container_starts_the_upgrade_unit(tmp_path):
    answer = _launch_on_a_host_running("daturaai/pytorch:latest", tmp_path)

    assert answer == ("upgrade_launched", True)


def test_every_host_has_exactly_one_slot_in_48_hours(monkeypatch):
    hours = []
    for hour in range(0, 48, 6):
        monkeypatch.setattr(sysbox_upgrade.time, "time", lambda hour=hour: 1_800_000_000 + hour * 3600)
        hours.append(sysbox_upgrade.in_slot("executor-123"))

    assert hours.count(True) == 1
