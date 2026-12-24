"""DAH: hosts set up before 16 Nov lack the needrestart guard; the scrape reports it, the check warns."""

import difflib
import os
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from neurons.validators.src.services.task.checks.needrestart_guard import (
    NeedrestartGuardCheck,
)

from neurons.validators.tests.helpers import build_scrape_namespace
from tests.helpers import build_state

SRC = Path(__file__).resolve().parents[1] / "src"
SETUP_SCRIPT = Path(__file__).resolve().parents[2] / "executor" / "nvidia_docker_sysbox_setup.sh"
GUARD = "/etc/needrestart/conf.d/lium-container-runtime.conf"
# Ubuntu 24.04's needrestart 3.6 config, verbatim: data, then the block that evals conf.d/*.conf
STOCK_MAIN = (
    Path(__file__).resolve().parent / "fixtures" / "needrestart_ubuntu2404.conf"
).read_text()


def _read(host_root: Path):
    ns = build_scrape_namespace(
        SRC / "miner_jobs" / "machine_scrape.py",
        {
            "get_needrestart_guard",
            "needrestart_data_line",
            "NEEDRESTART_GUARD_FILE",
            "NEEDRESTART_GUARD_SERVICES",
            "NEEDRESTART_GUARD_UNITS",
        },
        {"difflib": difflib, "os": os, "re": re},
    )
    return ns["get_needrestart_guard"](str(host_root))[:2]


def _reason(host_root: Path):
    ns = build_scrape_namespace(
        SRC / "miner_jobs" / "machine_scrape.py",
        {
            "get_needrestart_guard",
            "needrestart_data_line",
            "NEEDRESTART_GUARD_FILE",
            "NEEDRESTART_GUARD_SERVICES",
            "NEEDRESTART_GUARD_UNITS",
        },
        {"difflib": difflib, "os": os, "re": re},
    )
    return ns["get_needrestart_guard"](str(host_root))[2]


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


SECRET = "SAMPLE-SECRET-MARKER"  # a fake, recognisable value; it must not reach any output


@pytest.mark.parametrize(
    ("file", "text"),
    [
        (GUARD, None),  # appended to the guard file
        ("/etc/needrestart/needrestart.conf", f"my $webhook_token = '{SECRET}';\n" + STOCK_MAIN),
        ("/etc/needrestart/needrestart.conf", STOCK_MAIN + f"my $webhook_token = '{SECRET}';\n"),
        ("/etc/needrestart/conf.d/00-local.conf", f"my $webhook_token = '{SECRET}';\n"),
        ("/etc/needrestart/conf.d/zz-local.conf", f"my $webhook_token = '{SECRET}';\n"),
    ],
)
@pytest.mark.asyncio
async def test_a_secret_on_a_config_line_reaches_neither_the_specs_nor_the_event(tmp_path, context_factory, file, text):
    # lio#2333 review: a reason names file, line and category, never the line's text
    host = _host(tmp_path, _setup_script_guard() + (f"\nmy $webhook_token = '{SECRET}';\n" if text is None else ""))
    if text is not None:
        (host / file.lstrip("/")).write_text(text)
    guard, unguarded = _read(host)
    reason = _reason(host)
    assert guard == "partial" and file in reason and " line " in reason
    specs = {"needrestart_guard": guard, "needrestart_guard_unguarded": unguarded, "needrestart_guard_reason": reason}
    assert SECRET not in repr(specs)
    ssh = AsyncMock()
    ssh.run.return_value = SimpleNamespace(exit_status=0, stdout="needrestart_guard_unchanged\n", stderr="")

    result = await NeedrestartGuardCheck().run(context_factory(state=build_state(specs=specs), ssh=ssh))

    assert SECRET not in repr(result.event)
    assert result.event.what_we_saw["reason"] == reason
