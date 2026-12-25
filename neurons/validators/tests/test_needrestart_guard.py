"""DAH: hosts set up before 16 Nov lack the needrestart guard; the scrape reports it, the check warns."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from neurons.validators.src.services.task.checks.needrestart_guard import (
    NEEDRESTART_GUARD_TEXT,
    NeedrestartGuardCheck,
    needrestart_guard_inner,
    needrestart_guard_script,
)
from neurons.validators.src.services.task.messages import NeedrestartGuardMessages as Msg

from tests.helpers import build_state
from tests.test_sysbox_required_check import _rented_data

SETUP_SCRIPT = Path(__file__).resolve().parents[2] / "executor" / "nvidia_docker_sysbox_setup.sh"
GUARD = "/etc/needrestart/conf.d/lium-container-runtime.conf"
# Ubuntu 24.04's needrestart 3.6 config, verbatim: data, then the block that evals conf.d/*.conf
STOCK_MAIN = (
    Path(__file__).resolve().parent / "fixtures" / "needrestart_ubuntu2404.conf"
).read_text()
ALL = ["sysbox", "docker", "containerd", "nvidia-fabricmanager", "nvidia-persistenced"]


def _host(tmp_path: Path, guard_text: str | None, needrestart: bool = True) -> Path:
    if needrestart:
        (tmp_path / "etc/needrestart/conf.d").mkdir(parents=True)
        (tmp_path / "etc/needrestart/needrestart.conf").write_text(STOCK_MAIN)
    if guard_text is not None:
        (tmp_path / GUARD.lstrip("/")).write_text(guard_text)
    return tmp_path


def _setup_script_guard() -> str:
    # the exact file the setup script writes, so the scrape and the script cannot drift apart
    script = SETUP_SCRIPT.read_text()
    return script.split("<<'NRCONF'\n", 1)[1].split("\nNRCONF\n", 1)[0]


def test_the_remediation_carries_every_line_the_setup_script_writes():
    for line in _setup_script_guard().splitlines():
        if line.startswith("$nrconf"):
            assert line in Msg.MISSING.remediation


def _ssh(stdout: str):
    return SimpleNamespace(run=AsyncMock(return_value=SimpleNamespace(exit_status=0, stdout=stdout, stderr="")))


@pytest.mark.asyncio
@pytest.mark.parametrize("guard", ["missing", "partial"])
@pytest.mark.parametrize("rented", [False, True])
async def test_an_unguarded_host_gets_the_guard_written_and_keeps_its_score(context_factory, guard, rented):
    specs = {"needrestart_guard": guard, "needrestart_guard_unguarded": ["sysbox"]}
    state = build_state(specs=specs, rented_data=_rented_data() if rented else None)
    ssh = _ssh("needrestart_guard_set host\n")

    result = await NeedrestartGuardCheck().run(context_factory(state=state, ssh=ssh))

    assert result.passed is True
    assert result.event.reason_code == Msg.WRITTEN.reason
    assert not result.updates
    assert ssh.run.await_args.args[0] == needrestart_guard_script()


@pytest.mark.asyncio
@pytest.mark.parametrize("stdout", ["needrestart_guard_failed host write_denied\n", "needrestart_guard_skipped no_nsenter\n"])
async def test_a_host_the_write_does_not_reach_warns_and_keeps_its_score(context_factory, stdout):
    state = build_state(specs={"needrestart_guard": "missing"})

    result = await NeedrestartGuardCheck().run(context_factory(state=state, ssh=_ssh(stdout)))

    assert result.passed is True
    assert result.event.reason_code == Msg.MISSING.reason
    assert result.event.severity == "warning"
    assert GUARD in Msg.MISSING.remediation


@pytest.mark.asyncio
async def test_an_ssh_error_in_the_write_never_fails_the_check(context_factory):
    ssh = SimpleNamespace(run=AsyncMock(side_effect=OSError("connection lost")))

    result = await NeedrestartGuardCheck().run(context_factory(state=build_state(specs={"needrestart_guard": "missing"}), ssh=ssh))

    assert result.passed is True
    assert result.event.reason_code == Msg.MISSING.reason


@pytest.mark.asyncio
async def test_dry_run_writes_nothing(context_factory):
    ssh = _ssh("")

    result = await NeedrestartGuardCheck(write=False).run(
        context_factory(state=build_state(specs={"needrestart_guard": "missing"}), ssh=ssh)
    )

    assert result.event.reason_code == Msg.MISSING.reason
    ssh.run.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "specs,reason",
    [
        ({"needrestart_guard": "present"}, Msg.OK.reason),
        ({"needrestart_guard": "no_needrestart"}, Msg.OK.reason),
        ({}, Msg.UNKNOWN.reason),  # old scrape or no host view, and the write did not run: unknown, never a warning
    ],
)
async def test_guarded_or_unknown_hosts_pass_quietly(context_factory, specs, reason):
    ssh = _ssh("needrestart_guard_skipped no_needrestart\n")

    result = await NeedrestartGuardCheck().run(context_factory(state=build_state(specs=specs), ssh=ssh))

    assert result.passed is True
    assert result.event.reason_code == reason
    assert ssh.run.await_count == (0 if specs else 1)


@pytest.mark.parametrize("pipeline", ["build_checks", "build_fast_path_checks", "build_dry_run_checks"])
def test_the_guard_runs_right_after_the_scrape_before_any_fatal_check(pipeline):
    from neurons.validators.src.services.task.pipeline_factory import PipelineFactory

    names = [type(c).__name__ for c in getattr(PipelineFactory, pipeline)()]

    assert names[names.index("MachineSpecScrapeCheck") + 1] == "NeedrestartGuardCheck"


def test_the_written_guard_is_exactly_the_setup_scripts(tmp_path):
    assert NEEDRESTART_GUARD_TEXT == _setup_script_guard()
    host = _host(tmp_path, None)

    first = subprocess.run(["sh", "-c", needrestart_guard_inner(str(host))], capture_output=True, text=True, check=True)
    second = subprocess.run(["sh", "-c", needrestart_guard_inner(str(host))], capture_output=True, text=True, check=True)

    assert (first.stdout, second.stdout) == ("needrestart_guard_set host\n", "")
    assert (host / GUARD.lstrip("/")).read_text() == _setup_script_guard() + "\n"


def test_no_guard_is_written_without_needrestart(tmp_path):
    out = subprocess.run(["sh", "-c", needrestart_guard_inner(str(tmp_path))], capture_output=True, text=True, check=True)

    assert out.stdout == "needrestart_guard_skipped no_needrestart\n"
    assert not (tmp_path / "etc").exists()


@pytest.mark.asyncio
async def test_the_partial_reason_reaches_the_event(context_factory):
    specs = {"needrestart_guard": "partial", "needrestart_guard_unguarded": ALL, "needrestart_guard_reason": "why"}
    ssh = AsyncMock()
    ssh.run.return_value = SimpleNamespace(exit_status=0, stdout="needrestart_guard_unchanged\n", stderr="")

    result = await NeedrestartGuardCheck().run(context_factory(state=build_state(specs=specs), ssh=ssh))

    assert result.event.what_we_saw["reason"] == "why"
