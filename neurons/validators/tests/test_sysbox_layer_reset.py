"""DAH-6804: the boot-time layer reset reaches existing Sysbox hosts: the scrape reads its version, the check installs it."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from neurons.validators.src.services.task.checks.sysbox_layer_reset import (
    INSTALL_COMMAND,
    PROGRAM_HASH_COMMAND,
    REMOVE_COMMAND,
    RESET_PROGRAM,
    SysboxLayerResetCheck,
    setup_script,
    shipped_program_sha256,
)
from neurons.validators.src.services.task.messages import SysboxLayerResetMessages as Msg
from neurons.validators.tests.helpers import build_scrape_namespace

from core.config import settings
from tests.helpers import build_state
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from tests.test_sysbox_required_check import _rented_data

SRC = Path(__file__).resolve().parents[1] / "src"
SETUP_SCRIPT = Path(__file__).resolve().parents[2] / "executor" / "nvidia_docker_sysbox_setup.sh"
UNIT = "etc/systemd/system/lium-sysbox-layer-reset.service"
HOTKEY = "5HotkeyOnTheAllowlist"
CURRENT = int(re.search(r"^LAYER_RESET_VERSION=(\d+)$", SETUP_SCRIPT.read_text(), re.M).group(1))


def _read(host_root: Path):
    ns = build_scrape_namespace(
        SRC / "miner_jobs" / "machine_scrape.py",
        {"get_sysbox_layer_reset_version", "SYSBOX_LAYER_RESET_UNIT", "SYSBOX_LAYER_RESET_VERSION_LINE"},
        {"os": os, "re": re},
    )
    return ns["get_sysbox_layer_reset_version"](str(host_root))


def _unit(tmp_path: Path, first_line: str) -> Path:
    (tmp_path / UNIT).parent.mkdir(parents=True)
    (tmp_path / UNIT).write_text(first_line + "\n[Unit]\nDescription=Lium: shift sysbox pods' layers back\n")
    return tmp_path


def test_the_unit_the_setup_script_writes_reads_as_its_version(tmp_path):
    # the line the setup script inserts first (once the unit is enabled), with its own version: scrape and script
    # cannot drift apart
    line = re.search(r'sed -i "1i (# lium-layer-reset-.*version=\$LAYER_RESET_VERSION)" "\$unit"', SETUP_SCRIPT.read_text()).group(1)
    line = line.replace("$LAYER_RESET_VERSION", str(CURRENT))
    assert _read(_unit(tmp_path / "linked", line.replace("${no_link:+no-link-}", ""))) == CURRENT
    # without the containers link it reads as an old unit, so the next check runs the step again
    assert _read(_unit(tmp_path / "no-link", line.replace("${no_link:+no-link-}", "no-link-"))) == 1


def test_no_unit_reads_as_not_installed(tmp_path):
    (tmp_path / "etc").mkdir()
    assert _read(tmp_path) == 0


@pytest.mark.parametrize("first_line", ["[Unit]", "# lium-layer-reset-version=", "# lium-layer-reset-version=2 x"])
def test_a_unit_without_a_version_line_reads_as_the_pre_marker_install(tmp_path, first_line):
    assert _read(_unit(tmp_path, first_line)) == 1


def test_no_host_view_raises_so_the_scrape_reports_unknown():
    with pytest.raises(RuntimeError, match="no host view"):
        _read(Path("/"))


def test_the_validator_ships_the_setup_scripts_version():
    assert setup_script() is not None
    # 4 is lio#2457's (DAH-7052) program: one number never names two programs
    assert setup_script()[1] == CURRENT > 4


def _executor_tests():
    spec = importlib.util.spec_from_file_location("executor_layer_reset", SETUP_SCRIPT.parent / "tests" / "test_sysbox_setup_layer_reset.py")
    executor_tests = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(executor_tests)
    return executor_tests


def test_the_shipped_program_hash_is_the_installed_programs(tmp_path):
    # the hash compared on the host is of the file the setup script actually writes, byte for byte
    _executor_tests()._install(tmp_path)

    program = (tmp_path / "usr/local/sbin/lium-sysbox-layer-reset").read_bytes()
    assert shipped_program_sha256() == hashlib.sha256(program).hexdigest()


def test_a_moved_docker_folder_reads_as_a_stale_link_until_one_install(tmp_path):
    inner = re.search(r"sh -c '(.*)' 2>/dev/null \|\| echo read_failed", PROGRAM_HASH_COMMAND).group(1)
    for path in ("/var/lib/docker/containers", RESET_PROGRAM):
        inner = inner.replace(path, f"{tmp_path}{path}")
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/docker").write_text('#!/bin/sh\necho "$DATA_ROOT"\n')
    (tmp_path / "bin/docker").chmod(0o755)
    old, new = tmp_path / "old", tmp_path / "new"
    for root in (old, new):
        (root / "containers").mkdir(parents=True)

    def read(data_root) -> str:
        env = {**os.environ, "PATH": f"{tmp_path}/bin:{os.environ['PATH']}", "DATA_ROOT": str(data_root)}
        return subprocess.run(["sh", "-c", inner], capture_output=True, text=True, env=env).stdout.split(" ")[0].strip()

    def install(data_root) -> None:
        assert _executor_tests()._install_on_a_live_host(tmp_path, enable_fails=False, data_root=str(data_root)).returncode == 0

    install(old)
    assert read(old) == shipped_program_sha256()
    assert read(new) == "link_stale"
    install(new)
    assert read(new) == shipped_program_sha256()
    # Docker does not answer, or its folder is not there: nothing is known about the link, so nothing is installed again
    assert read("") == read(tmp_path / "gone") == shipped_program_sha256()


def _ssh(stdout: str):
    return SimpleNamespace(run=AsyncMock(return_value=SimpleNamespace(exit_status=0, stdout=stdout, stderr="")))


def _run(context_factory, specs, ssh, write=True, hotkey=HOTKEY, rented=False):
    state = build_state(specs=specs, rented_data=_rented_data() if rented else RentedExecutorsResponse(executors={}))
    return SysboxLayerResetCheck(write=write).run(context_factory(state=state, ssh=ssh, miner_hotkey=hotkey))


@pytest.fixture
def mode(monkeypatch):
    def _set(value: str, hotkeys: str = HOTKEY):
        monkeypatch.setattr(settings, "SYSBOX_LAYER_RESET_INSTALL", value)
        monkeypatch.setattr(settings, "SYSBOX_LAYER_RESET_INSTALL_HOTKEYS", hotkeys)

    return _set


@pytest.mark.asyncio
@pytest.mark.parametrize("installed", [0, 1, CURRENT - 1])
async def test_an_outdated_idle_host_gets_the_shipped_script_installed_and_keeps_its_score(context_factory, mode, installed):
    mode("all")
    ssh = _ssh(f"layer_reset_installed {CURRENT}\n")

    result = await _run(context_factory, {"sysbox_layer_reset_version": installed}, ssh)

    assert (result.passed, result.event.reason_code, result.updates) == (True, Msg.INSTALLED.reason, {})
    assert ssh.run.await_args.args[0] == INSTALL_COMMAND
    assert ssh.run.await_args.kwargs["input"] == SETUP_SCRIPT.read_text()


@pytest.mark.asyncio
@pytest.mark.parametrize("value,hotkeys,hotkey", [("off", HOTKEY, HOTKEY), ("allowlist", "5Other", HOTKEY)])
async def test_outside_the_rollout_it_reports_and_installs_nothing(context_factory, mode, value, hotkeys, hotkey):
    mode(value, hotkeys)
    ssh = _ssh("")

    result = await _run(context_factory, {"sysbox_layer_reset_version": 0}, ssh, hotkey=hotkey)

    assert (result.passed, result.event.reason_code, result.event.severity) == (True, Msg.OUTDATED.reason, "info")
    ssh.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_allowlisted_hotkey_gets_it(context_factory, mode):
    mode("allowlist", f"5Other, {HOTKEY}")
    ssh = _ssh(f"layer_reset_installed {CURRENT}\n")

    result = await _run(context_factory, {"sysbox_layer_reset_version": 0}, ssh)

    assert result.event.reason_code == Msg.INSTALLED.reason


@pytest.mark.asyncio
async def test_dry_run_installs_nothing(context_factory, mode):
    mode("all")
    ssh = _ssh("")

    result = await _run(context_factory, {"sysbox_layer_reset_version": 0}, ssh, write=False)

    assert result.event.reason_code == Msg.OUTDATED.reason
    ssh.run.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stdout",
    [
        "layer_reset_failed install\n",
        "layer_reset_failed nsenter_failed\n",
        "layer_reset_installed 1\n",  # an older script answered: not this validator's version
        "",
    ],
)
async def test_a_host_the_install_does_not_reach_warns_and_keeps_its_score(context_factory, mode, stdout):
    mode("all")

    result = await _run(context_factory, {"sysbox_layer_reset_version": 0}, _ssh(stdout))

    assert (result.passed, result.event.reason_code, result.event.severity) == (True, Msg.INSTALL_FAILED.reason, "warning")
    assert "--install-layer-reset" in Msg.INSTALL_FAILED.remediation


@pytest.mark.asyncio
@pytest.mark.parametrize("stdout", ["layer_reset_skipped no_python3\n", "layer_reset_skipped no_systemd\n"])
async def test_a_host_the_script_skips_is_told_apart_from_a_failed_install(context_factory, mode, stdout):
    # the script refused this host, so another install would skip again: not "could not be installed" + install steps
    mode("all")

    result = await _run(context_factory, {"sysbox_layer_reset_version": 0}, _ssh(stdout))

    assert (result.passed, result.event.reason_code, result.event.severity) == (True, Msg.INSTALL_SKIPPED.reason, "info")
    assert result.event.what_we_saw["install"] == "skipped " + stdout.split()[1]
    assert not Msg.INSTALL_SKIPPED.remediation


@pytest.mark.asyncio
async def test_a_failed_install_keeps_its_step_and_why_printable_and_bounded(context_factory, mode):
    mode("all")
    stdout = "layer_reset_failed enable Failed to enable unit: \x1b[31mread-only\x00 file system" + " x" * 200 + "\n"

    result = await _run(context_factory, {"sysbox_layer_reset_version": 0}, _ssh(stdout))

    install = result.event.what_we_saw["install"]
    assert install.startswith("failed enable Failed to enable unit: ?[31mread-only? file system")
    assert len(install) == 200 and all(" " <= c <= "~" for c in install)


@pytest.mark.asyncio
async def test_an_ssh_error_in_the_install_never_fails_the_check(context_factory, mode):
    mode("all")
    ssh = SimpleNamespace(run=AsyncMock(side_effect=OSError("connection lost")))

    result = await _run(context_factory, {"sysbox_layer_reset_version": 0}, ssh)

    assert (result.passed, result.event.reason_code) == (True, Msg.INSTALL_FAILED.reason)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "specs,reason",
    [
        ({"sysbox_layer_reset_version": CURRENT + 1}, Msg.OK.reason),  # a newer setup script ran on the host
        ({}, Msg.UNKNOWN.reason),  # not a Sysbox host, or an old scrape
        ({"sysbox_layer_reset_scrape_error": "RuntimeError('no host view')"}, Msg.UNKNOWN.reason),
        ({"sysbox_layer_reset_version": True}, Msg.UNKNOWN.reason),
    ],
)
async def test_current_or_unknown_hosts_pass_quietly(context_factory, mode, specs, reason):
    mode("all")
    ssh = _ssh("")

    result = await _run(context_factory, specs, ssh)

    assert (result.passed, result.event.reason_code) == (True, reason)
    ssh.run.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hash_stdout",
    [None, "read_failed\n", "", "not-a-hash  /usr/local/sbin/lium-sysbox-layer-reset\n"],
)
async def test_a_host_at_the_shipped_version_with_this_program_or_an_unreadable_one_passes_quietly(
    context_factory, mode, hash_stdout
):
    # an unreadable program is left alone: reinstalling on every read error would never settle
    mode("all")
    if hash_stdout is None:
        hash_stdout = f"{shipped_program_sha256()}  /usr/local/sbin/lium-sysbox-layer-reset\n"
    ssh = _ssh(hash_stdout)

    result = await _run(context_factory, {"sysbox_layer_reset_version": CURRENT}, ssh)

    assert (result.passed, result.event.reason_code) == (True, Msg.OK.reason)
    assert [c.args[0] for c in ssh.run.await_args_list] == [PROGRAM_HASH_COMMAND]


OTHER_PROGRAM = "0" * 64 + "  /usr/local/sbin/lium-sysbox-layer-reset\n"


def _hash_then_install(install_stdout: str, read_stdout: str = OTHER_PROGRAM):
    other = SimpleNamespace(exit_status=0, stdout=read_stdout, stderr="")
    installed = SimpleNamespace(exit_status=0, stdout=install_stdout, stderr="")
    return SimpleNamespace(run=AsyncMock(side_effect=[other, installed]))


@pytest.mark.asyncio
@pytest.mark.parametrize("read_stdout", [OTHER_PROGRAM, "link_stale\n"])
async def test_another_program_or_a_stale_link_under_the_same_version_is_reinstalled(context_factory, mode, read_stdout):
    # two open branches once both shipped version 4 (lio#2457, lio#2533): the number alone does not say current
    mode("all")
    ssh = _hash_then_install(f"layer_reset_installed {CURRENT}\n", read_stdout)

    result = await _run(context_factory, {"sysbox_layer_reset_version": CURRENT}, ssh)

    assert (result.passed, result.event.reason_code) == (True, Msg.INSTALLED.reason)
    assert [c.args[0] for c in ssh.run.await_args_list] == [PROGRAM_HASH_COMMAND, INSTALL_COMMAND]


@pytest.mark.asyncio
async def test_another_program_under_the_same_version_outside_the_rollout_reports_outdated(context_factory, mode):
    mode("off")
    ssh = _hash_then_install("")

    result = await _run(context_factory, {"sysbox_layer_reset_version": CURRENT}, ssh)

    assert (result.passed, result.event.reason_code, result.event.what_we_saw["program"]) == (True, Msg.OUTDATED.reason, "differs")
    assert ssh.run.await_count == 1


@pytest.mark.parametrize("pipeline", ["build_checks", "build_fast_path_checks", "build_dry_run_checks"])
def test_it_runs_right_after_the_needrestart_guard_before_any_fatal_check(pipeline):
    from neurons.validators.src.services.task.pipeline_factory import PipelineFactory

    names = [type(c).__name__ for c in getattr(PipelineFactory, pipeline)()]

    assert names[names.index("NeedrestartGuardCheck") + 1] == "SysboxLayerResetCheck"


@pytest.mark.asyncio
async def test_an_image_built_without_the_setup_script_installs_nothing(context_factory, mode, monkeypatch, tmp_path):
    # an empty script file (no image ships one since DAH-6980: a build without the executor_setup context fails)
    from neurons.validators.src.services.task.checks import sysbox_layer_reset

    (tmp_path / "nvidia_docker_sysbox_setup.sh").write_text("")
    monkeypatch.setattr(sysbox_layer_reset, "SETUP_SCRIPT_PATHS", (tmp_path / "nvidia_docker_sysbox_setup.sh",))
    sysbox_layer_reset.setup_script.cache_clear()
    mode("all")
    ssh = _ssh("")
    try:
        result = await _run(context_factory, {"sysbox_layer_reset_version": 0}, ssh)
    finally:
        sysbox_layer_reset.setup_script.cache_clear()

    assert (result.passed, result.event.reason_code) == (True, Msg.UNKNOWN.reason)
    ssh.run.assert_not_awaited()


def test_every_scrape_key_is_registered_in_both_obfuscation_tables():
    # a key only in ORIGINAL_KEYS ships unobfuscated in the scrape binary; one only in generate_key_mappings is
    # stripped by the backend model. Checking the whole tables keeps the next new key from missing either.
    from neurons.validators.tests.test_scrape_disk_breakdown import _obfuscation_tables

    original_keys, mapped_keys = _obfuscation_tables()

    assert {"data_sysbox_layer_reset_version", "data_sysbox_layer_reset_scrape_error"} <= mapped_keys
    assert sorted(original_keys - mapped_keys) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [None, "RUNNING", "STOPPED", "no list"])
async def test_a_rented_host_gets_the_install_too(context_factory, mode, status):
    # the install starts, stops and restarts nothing (test_sysbox_setup_layer_reset.py), so a rented host, a stopped
    # pod's or one with no rented list this cycle, gets it now rather than at an idle cycle that may never come
    mode("all")
    rented = None
    if status != "no list":
        rented = _rented_data(miner_hotkey=HOTKEY)
        rented.executors["executor-123"].pods[0].status = status
    ssh = _ssh(f"layer_reset_installed {CURRENT}\n")
    state = build_state(specs={"sysbox_layer_reset_version": 0}, rented_data=rented)

    result = await SysboxLayerResetCheck().run(context_factory(state=state, ssh=ssh, miner_hotkey=HOTKEY))

    assert (result.passed, result.event.reason_code) == (True, Msg.INSTALLED.reason)
    assert ssh.run.await_args.args[0] == INSTALL_COMMAND


def test_off_is_the_default():
    fields = getattr(type(settings), "model_fields", None) or type(settings).__fields__
    assert fields["SYSBOX_LAYER_RESET_INSTALL"].default == "off"


@pytest.mark.asyncio
@pytest.mark.parametrize("installed", [1, CURRENT - 1, CURRENT, CURRENT + 1])
async def test_remove_runs_the_scripts_remove_on_an_idle_host_with_the_unit(context_factory, mode, installed):
    # DAH-7052: every host, allowlisted or not, whatever version it has
    mode("remove", "")
    ssh = _ssh("layer_reset_removed\n")

    result = await _run(context_factory, {"sysbox_layer_reset_version": installed}, ssh, hotkey="5NotListed")

    assert (result.passed, result.event.reason_code, result.updates) == (True, Msg.REMOVED.reason, {})
    assert ssh.run.await_args.args[0] == REMOVE_COMMAND
    assert "--remove-layer-reset" in REMOVE_COMMAND and "--install-layer-reset" not in REMOVE_COMMAND
    assert ssh.run.await_args.kwargs["input"] == SETUP_SCRIPT.read_text()


@pytest.mark.asyncio
async def test_remove_leaves_a_host_without_the_unit_alone(context_factory, mode):
    mode("remove")
    ssh = _ssh("")

    result = await _run(context_factory, {"sysbox_layer_reset_version": 0}, ssh)

    assert (result.passed, result.event.reason_code) == (True, Msg.OK.reason)
    ssh.run.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("write,rented", [(False, False), (True, True)])
async def test_remove_waits_for_an_idle_host_and_skips_dry_run(context_factory, mode, write, rented):
    mode("remove")
    ssh = _ssh("layer_reset_removed\n")

    result = await _run(context_factory, {"sysbox_layer_reset_version": CURRENT}, ssh, write=write, rented=rented)

    assert (result.passed, result.event.reason_code) == (True, Msg.REMOVE_PENDING.reason)
    ssh.run.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stdout",
    [
        "layer_reset_failed remove\n",
        "layer_reset_failed recovery_needed\n",
        "layer_reset_skipped not_root\n",
        "layer_reset_failed nsenter_failed\n",
        "",
    ],
)
async def test_a_remove_that_does_not_work_warns_and_keeps_the_score(context_factory, mode, stdout):
    mode("remove")

    result = await _run(context_factory, {"sysbox_layer_reset_version": CURRENT}, _ssh(stdout))

    assert (result.passed, result.event.reason_code, result.event.severity) == (True, Msg.REMOVE_FAILED.reason, "warning")
    assert "--remove-layer-reset" in Msg.REMOVE_FAILED.remediation
