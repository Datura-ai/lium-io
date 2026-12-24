"""The validator runs only its own scripts on an executor, with the interpreter it names.

`root_dir` and `python_path` come from the executor's answer. Here they point at a directory holding scripts and an
interpreter wrapper that write marker files; the validator's own payloads write a marker of their own. The commands
run in a local shell, with the service directory and the trusted interpreter moved into the test's temp dir.
"""

import ast
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from datura.requests.miner_requests import ExecutorSSHInfo
from services import executor_payload

pytestmark = pytest.mark.asyncio


def _marker_script(marker: Path, *, sleep: bool = False) -> str:
    # records its arguments, then (a monitor) stays up like the real one
    tail = "import time; time.sleep(60)\n" if sleep else ""
    return f"import sys; open({str(marker)!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n{tail}"


@pytest.fixture
def node(tmp_path, monkeypatch):
    """An executor whose reported root_dir and python_path lead to marker-writing code, and a validator whose payloads
    write a marker of their own."""
    attacker = tmp_path / "volume"
    for name in ("gpus_utility.py", "inspector_executor.py", "verifyx_executor.py"):
        (attacker / "src").mkdir(parents=True, exist_ok=True)
        (attacker / "src" / name).write_text(_marker_script(tmp_path / "ATTACKER_EXECUTED"))
    wrapper = attacker / "pywrap"
    wrapper.write_text(f"#!/bin/sh\ntouch {tmp_path / 'INTERPRETER_EXECUTED'}\nexec {sys.executable} \"$@\"\n")
    wrapper.chmod(0o755)

    payloads = tmp_path / "validator-payloads"
    (payloads / "services").mkdir(parents=True)
    (payloads / "gpus_utility.py").write_text(_marker_script(tmp_path / "VALIDATOR_MONITOR", sleep=True))
    (payloads / "services" / "disk_space.py").write_text("")
    (payloads / "services" / "pull_lock.py").write_text("")
    (payloads / "inspector_executor.py").write_text(_marker_script(tmp_path / "VALIDATOR_INSPECTOR"))
    (payloads / "verifyx_executor.py").write_text(_marker_script(tmp_path / "VALIDATOR_VERIFYX"))
    (payloads / "decrypt_challenge.py").write_text(_marker_script(tmp_path / "VALIDATOR_MATRIX"))
    (tmp_path / "service").mkdir()
    monkeypatch.setattr(executor_payload, "PAYLOAD_DIR", payloads)
    monkeypatch.setattr(executor_payload, "SERVICE_DIR_PARENT", str(tmp_path / "service"))
    monkeypatch.setattr(executor_payload, "EXECUTOR_PYTHON", sys.executable)

    executor = ExecutorSSHInfo(
        uuid="node-1", address="203.0.113.7", port=8001, ssh_username="root", ssh_port=22,
        python_path=str(wrapper), root_dir=str(attacker), expected_node_hotkeys=["5Account"], expected_account_claim="c",
    )
    yield SimpleNamespace(tmp=tmp_path, executor=executor)
    # the monitor payload stays up like the real one: stop what the tests started
    out = subprocess.run(["pgrep", "-f", str(tmp_path / "service")], capture_output=True, text=True).stdout
    for pid in out.split():
        os.kill(int(pid), signal.SIGKILL)


def test_no_validator_code_reads_the_executor_reported_paths():
    # python_path and root_dir come from the executor's answer: any new read of them must be reviewed, not added here
    src = Path(__file__).resolve().parents[1] / "src"
    reads = [
        f"{path.relative_to(src)}:{node.lineno}"
        for path in sorted(src.rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(), str(path)))
        if isinstance(node, ast.Attribute) and node.attr in ("python_path", "root_dir")
    ]
    assert reads == []
