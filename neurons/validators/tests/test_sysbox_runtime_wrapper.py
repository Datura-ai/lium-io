"""DAH-7354: the validator installs lium-sysbox-runc on Sysbox hosts and turns its log lines into events."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from neurons.validators.src.services.task.checks import sysbox_runtime_wrapper as mod
from neurons.validators.src.services.task.checks.sysbox_runtime_wrapper import (
    INSTALL_COMMAND,
    READ_COMMAND,
    REMOVE_COMMAND,
    SysboxRuntimeWrapperCheck,
    setup_script,
)
from neurons.validators.src.services.task.messages import SysboxRuntimeWrapperMessages as Msg

from core.config import settings
from tests.helpers import build_state

SETUP_SCRIPT = Path(__file__).resolve().parents[2] / "executor" / "nvidia_docker_sysbox_setup.sh"
CURRENT = int(
    re.search(r"^SYSBOX_RUNTIME_WRAPPER_VERSION=(\d+)$", SETUP_SCRIPT.read_text(), re.M).group(1)
)
HOTKEY = "5HotkeyOnTheAllowlist"
SYSBOX = {"sysbox_layer_reset_version": 4}


def _line(event, container="c1", detail="d"):
    return json.dumps(
        {"at": "2026-11-28T20:00:00Z", "event": event, "container": container, "detail": detail}
    )


class _Ssh:
    """Answers the read with read_out, the install/remove with change_out; records the commands."""

    def __init__(self, read_out: str, change_out: str = ""):
        self.read_out, self.change_out, self.commands = read_out, change_out, []
        self.run = AsyncMock(side_effect=self._run)

    async def _run(self, command, **kwargs):
        self.commands.append(command)
        return SimpleNamespace(
            exit_status=0,
            stdout=self.read_out if command == READ_COMMAND else self.change_out,
            stderr="",
        )


@pytest.fixture
def mode(monkeypatch):
    def _set(value: str, hotkeys: str = HOTKEY):
        monkeypatch.setattr(settings, "SYSBOX_RUNTIME_WRAPPER_INSTALL", value)
        monkeypatch.setattr(settings, "SYSBOX_RUNTIME_WRAPPER_INSTALL_HOTKEYS", hotkeys)

    return _set


def _run(context_factory, ssh, specs=SYSBOX, write=True, hotkey=HOTKEY):
    state = build_state(specs=specs)
    return SysboxRuntimeWrapperCheck(write=write).run(
        context_factory(state=state, ssh=ssh, miner_hotkey=hotkey)
    )


def test_off_is_the_default():
    assert type(settings).model_fields["SYSBOX_RUNTIME_WRAPPER_INSTALL"].default == "off"


def test_the_validator_ships_the_setup_scripts_version():
    assert setup_script() is not None and setup_script()[1] == CURRENT >= 1


@pytest.mark.asyncio
@pytest.mark.parametrize("installed", [0, CURRENT - 1])
async def test_an_old_or_missing_wrapper_is_installed_on_an_allowlisted_host(
    context_factory, mode, installed
):
    mode("allowlist")
    ssh = _Ssh(f"version {installed}\n", f"runtime_wrapper_installed {CURRENT}\n")
    result = await _run(context_factory, ssh)
    assert result.passed and result.event.reason_code == Msg.INSTALLED.reason
    assert ssh.commands == [READ_COMMAND, INSTALL_COMMAND]
    assert ssh.run.await_args_list[1].kwargs["input"] == setup_script()[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value, hotkey, write",
    [("off", HOTKEY, True), ("allowlist", "5Other", True), ("all", HOTKEY, False)],
)
async def test_outside_the_rollout_or_in_dry_run_it_reports_and_installs_nothing(
    context_factory, mode, value, hotkey, write
):
    mode(value)
    ssh = _Ssh("version 0\n")
    result = await _run(context_factory, ssh, hotkey=hotkey, write=write)
    assert result.passed and result.event.reason_code == Msg.OUTDATED.reason
    assert ssh.commands == [READ_COMMAND]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    ["runtime_wrapper_failed reload docker_info_mismatch", "", "layer_reset_failed nsenter_failed"],
)
async def test_a_failed_install_warns_and_keeps_the_score(context_factory, mode, answer):
    mode("all")
    result = await _run(context_factory, _Ssh("version 0\n", answer))
    assert result.passed and result.event.reason_code == Msg.INSTALL_FAILED.reason


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "specs", [{}, {"sysbox_layer_reset_version": None}, {"sysbox_layer_reset_version": True}]
)
async def test_a_host_not_known_as_sysbox_is_not_read(context_factory, mode, specs):
    mode("all")
    ssh = _Ssh("version 0\n")
    result = await _run(context_factory, ssh, specs=specs)
    assert result.event.reason_code == Msg.UNKNOWN.reason and ssh.commands == []


@pytest.mark.asyncio
@pytest.mark.parametrize("read_out", ["read_failed\n", "", "garbage\n"])
async def test_an_unreadable_host_is_unknown_and_nothing_is_installed(
    context_factory, mode, read_out
):
    mode("all")
    ssh = _Ssh(read_out)
    result = await _run(context_factory, ssh)
    assert (
        result.passed
        and result.event.reason_code == Msg.UNKNOWN.reason
        and ssh.commands == [READ_COMMAND]
    )


@pytest.mark.asyncio
async def test_an_ssh_error_in_the_read_never_fails_the_check(context_factory, mode):
    mode("all")
    ssh = SimpleNamespace(run=AsyncMock(side_effect=OSError("reset")))
    result = await _run(context_factory, ssh)
    assert result.passed and result.event.reason_code == Msg.UNKNOWN.reason


@pytest.mark.asyncio
async def test_each_known_log_line_becomes_one_event_even_when_current(context_factory, mode):
    mode("off")
    out = "\n".join(
        [
            f"version {CURRENT}",
            _line("shifted_back"),
            "not json",
            _line("create_refused", detail="\x1b[31mx"),
            _line("unresolved"),
            _line("rm -rf"),
            json.dumps(["list"]),
        ]
    )
    result = await _run(context_factory, _Ssh(out))
    assert result.event.reason_code == Msg.OK.reason
    assert [e.reason_code for e in result.extra_events] == [
        Msg.SHIFTED_BACK.reason,
        Msg.CREATE_REFUSED.reason,
        Msg.UNRESOLVED.reason,
    ]
    assert (
        "\x1b" not in result.extra_events[1].model_dump_json()
        and "?[31mx" in result.extra_events[1].model_dump_json()
    )


@pytest.mark.asyncio
async def test_the_log_lines_are_bounded(context_factory, mode):
    mode("off")
    out = "\n".join(
        [f"version {CURRENT}"] + [_line("shifted_back", container=f"c{i}") for i in range(100)]
    )
    result = await _run(context_factory, _Ssh(out))
    assert len(result.extra_events) == mod.MAX_EVENTS


@pytest.mark.asyncio
async def test_remove_takes_an_installed_wrapper_out(context_factory, mode):
    mode("remove")
    ssh = _Ssh(f"version {CURRENT}\n", "runtime_wrapper_removed\n")
    result = await _run(context_factory, ssh)
    assert result.event.reason_code == Msg.REMOVED.reason and ssh.commands == [
        READ_COMMAND,
        REMOVE_COMMAND,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "installed, write, reason",
    [(0, True, Msg.OK.reason), (CURRENT, False, Msg.REMOVE_PENDING.reason)],
)
async def test_remove_leaves_a_host_without_it_alone_and_skips_dry_run(
    context_factory, mode, installed, write, reason
):
    mode("remove")
    ssh = _Ssh(f"version {installed}\n")
    result = await _run(context_factory, ssh, write=write)
    assert result.event.reason_code == reason and ssh.commands == [READ_COMMAND]


@pytest.mark.parametrize(
    "pipeline", ["build_checks", "build_fast_path_checks", "build_dry_run_checks"]
)
def test_it_runs_after_the_layer_reset_and_host_module_check(pipeline):
    from neurons.validators.src.services.task.pipeline_factory import PipelineFactory

    checks = getattr(PipelineFactory, pipeline)()
    names = [type(c).__name__ for c in checks]
    start = names.index("SysboxLayerResetCheck") + 1
    assert names[start : start + 2] == ["HostKtlsBlockCheck", "SysboxRuntimeWrapperCheck"]
    assert checks[start].write == (pipeline != "build_dry_run_checks")


# --- the host read, run in sh against a fake host -------------------------------------------------------------------


def _host_read(root: Path) -> str:
    inner = re.search(r"sh -c '(.*)' 2>/dev/null \|\| echo read_failed", READ_COMMAND).group(1)
    for path in (mod.WRAPPER_LOG, mod.DAEMON_JSON_FILE, "/etc/docker/daemon.json"):
        inner = inner.replace(path, str(root) + path)
    inner = inner.replace(f"sed -n 2p {mod.WRAPPER}", f"sed -n 2p {root}{mod.WRAPPER}")
    return subprocess.run(["sh", "-c", inner], capture_output=True, text=True, check=True).stdout


def _fake_host(root: Path, version_line: str | None, runtime_path: str) -> None:
    (root / "etc/docker").mkdir(parents=True)
    (root / "etc/docker/daemon.json").write_text(
        json.dumps({"runtimes": {"sysbox-runc": {"path": runtime_path}}})
    )
    (root / "var/log/lium").mkdir(parents=True)
    if version_line is not None:
        (root / mod.WRAPPER.lstrip("/")).parent.mkdir(parents=True)
        (root / mod.WRAPPER.lstrip("/")).write_text(
            f"#!/usr/bin/python3 -I\n{version_line}\nimport os\n"
        )


def test_the_host_read_reports_the_installed_version_and_each_log_line_once(tmp_path):
    _fake_host(tmp_path, f"# lium-sysbox-runc-version={CURRENT}", mod.WRAPPER)
    log = tmp_path / mod.WRAPPER_LOG.lstrip("/")
    log.write_text(_line("shifted_back") + "\n")
    assert mod.parse_read(_host_read(tmp_path)) == (CURRENT, [json.loads(_line("shifted_back"))])
    assert not log.exists() and not Path(f"{log}.read").exists()
    assert mod.parse_read(_host_read(tmp_path)) == (CURRENT, [])


def test_the_host_read_follows_a_custom_config_file(tmp_path):
    # dockerd --config-file: the install changed that file and recorded its path; the default file still has the old path
    _fake_host(tmp_path, f"# lium-sysbox-runc-version={CURRENT}", "/usr/bin/sysbox-runc")
    custom = tmp_path / "srv/docker.json"
    custom.parent.mkdir()
    custom.write_text(json.dumps({"runtimes": {"sysbox-runc": {"path": mod.WRAPPER}}}))
    (tmp_path / "etc/lium").mkdir()
    (tmp_path / mod.DAEMON_JSON_FILE.lstrip("/")).write_text(f"{custom}\n")
    assert mod.parse_read(_host_read(tmp_path)) == (CURRENT, [])


@pytest.mark.parametrize(
    "version_line, runtime_path",
    [
        (None, "/usr/bin/sysbox-runc"),
        (
            "# lium-sysbox-runc-version=1",
            "/usr/bin/sysbox-runc",
        ),  # the setup script's own run put the real path back
        ("# lium-sysbox-runc-version=x", mod.WRAPPER),
    ],
)
def test_a_wrapper_docker_does_not_run_reads_as_not_installed(tmp_path, version_line, runtime_path):
    _fake_host(tmp_path, version_line, runtime_path)
    assert mod.parse_read(_host_read(tmp_path)) == (0, [])
