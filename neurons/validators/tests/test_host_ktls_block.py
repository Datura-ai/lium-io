import logging
import os
import shlex
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import asyncssh
import pytest

from core.config import settings
from services.task.checks.host_ktls_block import HostKtlsBlockCheck
from services.task.pipeline import LoggerSink, StatusChangeTracker, _replays_after_session_drop
from tests.helpers import build_services

pytestmark = pytest.mark.asyncio
RULE = "etc/modprobe.d/lium-disable-ktls.conf"
CONTENT = "# Written by Lium\ninstall tls /bin/false\n"
LOADED = "tls 155648 1 - Live 0x0000000000000000\n"


def load_tls(root, *holders):
    (root / "proc/modules").write_text(LOADED)
    for name in ("", *holders):
        (root / "sys/module/tls/holders" / name).mkdir(parents=True, exist_ok=True)


@pytest.fixture
def connect(mocker):
    return mocker.patch("services.docker_service._connect_own_ssh")


@pytest.fixture
def host(tmp_path, mock_ssh_client, context_factory, monkeypatch, connect):
    (tmp_path / RULE).parent.mkdir(parents=True)
    (tmp_path / "sys/module").mkdir(parents=True)
    (tmp_path / "proc").mkdir()
    (tmp_path / "proc/modules").write_text("tls_helper 4096 0 - Live 0x0000000000000000\n")

    def run(command):
        *timeout, command = shlex.split(command)
        assert timeout == ["timeout", "-k", "5", "5", "sh", "-c"]
        *nsenter, script = shlex.split(command)
        assert nsenter == ["nsenter", "-t", "1", "-m", "--", "bash", "-c"]
        script = script.replace("$EUID", "0")
        for path in ("/etc/modprobe.d", "/proc/modules", "/sys/module"):
            script = script.replace(path, "." + path)
        stub = """
rmmod() {
    echo "$@" >> calls
    if [[ -f error ]]; then cat error >&2; return 1; fi
    : > proc/modules
    rm -r sys/module/tls
}
"""
        result = subprocess.run(
            ["/bin/bash", "-s"],
            input=stub + script,
            cwd=tmp_path,
            env={"PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
            timeout=5,
        )
        return SimpleNamespace(
            exit_status=result.returncode, stdout=result.stdout, stderr=result.stderr
        )

    connect.return_value.__aenter__.return_value = MagicMock(run=AsyncMock(side_effect=run))
    key = asyncssh.generate_private_key("ssh-ed25519").export_private_key().decode()
    ctx = context_factory(
        ssh=mock_ssh_client,
        services=build_services(shell=SimpleNamespace(private_key=key, known_hosts=None)),
        rented=True,
        default_extra={"executor_uuid": "executor-123"},
    )

    def cycle(mode, write=True, pid_mode="host", seconds=60, batch="a"):
        monkeypatch.setattr(settings, "HOST_KTLS_BLOCK", mode)
        ctx.state.specs["executor_pid_mode"] = pid_mode
        ctx.default_extra["job_batch_id"] = batch
        timed = ctx.model_copy(update={"deadline_monotonic": time.monotonic() + seconds})
        return HostKtlsBlockCheck(write=write).run(timed)

    yield cycle
    mock_ssh_client.run.assert_not_called()


async def test_off_skips_ssh_and_state(host, connect):
    result = await host("off")

    connect.assert_not_called()
    assert result.passed and "state" not in result.event.what_we_saw


@pytest.mark.parametrize("mode,write", [("log", True), ("all", False), ("remove", False)])
async def test_read_only_modes_leave_the_rule_and_loaded_module_alone(host, tmp_path, mode, write):
    rule = tmp_path / RULE
    rule.write_text("# Written by Lium\n")
    load_tls(tmp_path)

    result = await host(mode, write)

    assert result.event.what_we_saw["mode"] == "log"
    assert result.event.what_we_saw["state"] == "not_blocked"
    assert rule.read_text() == "# Written by Lium\n"
    assert not (tmp_path / "calls").exists()


async def test_log_reports_whether_tls_is_loaded_and_which_modules_hold_it(host, tmp_path):
    load_tls(tmp_path, "mlx5_core", "bonding")

    what = (await host("log")).event.what_we_saw

    assert (what["state"], what["tls_loaded"], what["held_by"]) == (
        "not_blocked",
        True,
        "bonding,mlx5_core",
    )


async def test_all_leaves_a_host_alone_when_a_module_depends_on_tls(host, tmp_path):
    load_tls(tmp_path, "mlx5_core")

    what = (await host("all")).event.what_we_saw

    assert (what["state"], what["held_by"]) == ("not_blocked", "mlx5_core")
    assert not (tmp_path / RULE).exists() and not (tmp_path / "calls").exists()


async def test_all_takes_its_rule_back_when_a_module_starts_to_depend_on_tls(host, tmp_path):
    load_tls(tmp_path)
    (tmp_path / "error").write_text("rmmod: ERROR: Module tls is in use\n")

    first = (await host("all")).event.what_we_saw
    load_tls(tmp_path, "bonding")
    second = (await host("all")).event.what_we_saw

    assert first["state"] == "blocked_in_use"
    assert (second["state"], second["held_by"]) == ("not_blocked", "bonding")
    assert not (tmp_path / RULE).exists()


async def test_missing_holders_list_is_unknown_and_writes_nothing(host, tmp_path):
    (tmp_path / "proc/modules").write_text(LOADED)

    what = (await host("all")).event.what_we_saw

    assert what["state"] == "unknown"
    assert not (tmp_path / RULE).exists() and not (tmp_path / "calls").exists()


async def test_all_replaces_only_different_content_on_a_rented_host(host, tmp_path):
    rule = tmp_path / RULE
    rule.write_text(CONTENT + "\n")

    first = await host("all")
    os.utime(rule, (1, 1))
    second = await host("all")

    assert first.event.what_we_saw["state"] == second.event.what_we_saw["state"] == "blocked"
    assert rule.read_text() == CONTENT and rule.stat().st_mtime == 1
    assert not (tmp_path / "calls").exists()


@pytest.mark.parametrize(
    "error,state",
    [
        ("Module tls is in use", "blocked_in_use"),
        ("could not remove module tls: Device or resource busy", "blocked_in_use"),
        ("could not remove module tls: Resource temporarily unavailable", "blocked_in_use"),
        ("could not remove module tls: Operation not permitted", "unknown"),
    ],
)
async def test_all_retries_a_refused_unload_next_cycle(host, tmp_path, error, state):
    load_tls(tmp_path)
    refusal = tmp_path / "error"
    refusal.write_text(f"rmmod: ERROR: {error}\n")

    first = await host("all")
    refusal.unlink()
    second = await host("all")

    what = first.event.what_we_saw
    assert (tmp_path / "calls").read_text() == "tls\ntls\n"
    assert (first.passed, first.updates, what["state"]) == (True, {}, state)
    assert what.get("reason") == (f"rmmod: ERROR: {error}" if state == "unknown" else None)
    assert second.event.what_we_saw["state"] == "blocked"


@pytest.mark.parametrize("ours,state", [(True, "not_blocked"), (False, "blocked_in_use")])
async def test_remove_requires_the_exact_marker_and_leaves_other_files(host, tmp_path, ours, state):
    load_tls(tmp_path)
    rule = tmp_path / RULE
    rule.write_text(CONTENT if ours else CONTENT.replace("Lium", "Lium elsewhere"))
    other = rule.with_name("other.conf")
    other.write_text(CONTENT)

    result = await host("remove")

    assert result.event.what_we_saw["state"] == state
    assert rule.exists() is not ours and other.read_text() == CONTENT
    assert not (tmp_path / "calls").exists()


async def test_builtin_takes_precedence_over_the_rule(host, tmp_path):
    (tmp_path / "sys/module/tls").mkdir()
    (tmp_path / RULE).write_text(CONTENT)

    result = await host("log")

    assert result.event.what_we_saw["state"] == "builtin"


async def test_missing_module_list_is_unknown(host, tmp_path):
    (tmp_path / "proc/modules").unlink()

    result = await host("log")

    assert result.passed and result.event.what_we_saw["state"] == "unknown"


@pytest.mark.parametrize(
    "options,dial_error,answer",
    [
        ({"pid_mode": "private"}, None, None),
        ({"pid_mode": None}, None, None),
        ({"seconds": 9}, None, None),
        ({}, OSError("lost"), None),
        ({}, TimeoutError(), None),
        ({}, None, TimeoutError()),
        ({}, None, SimpleNamespace(exit_status=0, stdout="blocked\ngarbage")),
        ({}, None, SimpleNamespace(exit_status=0, stdout="not_blocked 1mlx5_core")),
        ({}, None, SimpleNamespace(exit_status=1, stdout="blocked", stderr="denied\n" * 50)),
    ],
)
async def test_host_failure_or_garbage_never_changes_the_verdict(
    host, connect, options, dial_error, answer
):
    connection = connect.return_value.__aenter__
    connection.side_effect = dial_error
    run = connection.return_value.run
    run.side_effect = [answer]

    result = await host("all", **options)

    what = result.event.what_we_saw
    if options:
        connect.assert_not_called()
    else:
        connect.assert_called_once()
    if answer is None:
        run.assert_not_called()
    else:
        run.assert_awaited_once()
    assert not _replays_after_session_drop(HostKtlsBlockCheck())
    assert not HostKtlsBlockCheck.fatal and result.passed and not result.updates
    assert what["state"] == "unknown" and what["reason"]
    assert what["reason"].isprintable() and len(what["reason"]) <= 200


@pytest.mark.parametrize("second_batch,lines", [("b", 2), ("a", 1)])
async def test_each_cycle_logs_one_state_at_info(host, caplog, second_batch, lines):
    sink = LoggerSink(logging.getLogger(__name__), tracker=StatusChangeTracker())
    caplog.set_level(logging.INFO, logger=__name__)

    for batch in ("a", second_batch):
        result = await host("log", batch=batch)
        await sink.emit(result.event)

    expected = {
        "mode": "log",
        "state": "not_blocked",
        "tls_loaded": False,
        "held_by": "",
        "executor_uuid": "executor-123",
        "miner_hotkey": "miner-hotkey",
    }
    records = [r for r in caplog.records if r.name == __name__]
    assert [r.msg.extra["what_we_saw"] for r in records] == [expected] * lines
