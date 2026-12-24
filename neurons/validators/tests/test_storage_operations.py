import json
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID

import pytest
from services import executor_payload, storage_operations

OPERATION_ID = UUID("11111111-1111-4111-8111-111111111111")


class _HeldRedis:
    """Just the validator-side Redis calls the reporter record uses."""

    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.values[key] = value

    async def get(self, key: str) -> str | None:
        return self.values.get(key)

    async def sadd(self, *_: object) -> None:
        pass

    async def expire(self, *_: object) -> None:
        pass


REPORTER = {"api_url": "https://api.example", "auth_token": "t", "resource": "restore"}


def _planted_node_spec() -> None:
    # the provider writes what it likes on its node: a spec aimed at its own URL must never be followed
    spec = storage_operations.StorageOperationFiles.for_operation(OPERATION_ID).spec
    spec.write_text(json.dumps({"reporter": {**REPORTER, "api_url": "http://169.254.169.254/"}}))


@pytest.mark.asyncio
async def test_a_cancel_with_no_held_reporter_sends_nothing_even_with_a_node_spec(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(storage_operations, "REMOTE_OPERATION_DIRECTORY", tmp_path)
    monkeypatch.setattr(storage_operations, "CANCEL_MARKER_DIRECTORY", tmp_path / "reserve")
    report = AsyncMock(return_value=True)
    monkeypatch.setattr(storage_operations, "_report_operation_status", report)
    _planted_node_spec()

    async def run_locally(command: str, check: bool = False) -> SimpleNamespace:
        result = subprocess.run(["sh", "-c", command.replace("/usr/bin/docker", "true")], capture_output=True, text=True)
        return SimpleNamespace(exit_status=result.returncode, stdout=result.stdout, stderr=result.stderr)

    await storage_operations.cancel_storage_operation(SimpleNamespace(run=run_locally), _HeldRedis(), OPERATION_ID)

    report.assert_not_awaited()


@pytest.fixture
def node(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A stand-in executor: the operation directory, the staging parent and the validator's runner payload (a script
    the test writes per case), with every remote command run by a local shell."""
    monkeypatch.setattr(storage_operations, "REMOTE_OPERATION_DIRECTORY", storage_operations.PurePosixPath(str(tmp_path)))
    # the executor's reserve_data volume, outside the operation directory an executor restart wipes
    monkeypatch.setattr(storage_operations, "CANCEL_MARKER_DIRECTORY", storage_operations.PurePosixPath(str(tmp_path / "reserve")))
    monkeypatch.setattr(storage_operations, "supports_storage_operation", AsyncMock(return_value=True))
    monkeypatch.setattr(storage_operations, "report_launch_failure", AsyncMock())
    payloads = tmp_path / "payloads"
    payloads.mkdir()
    monkeypatch.setattr(executor_payload, "PAYLOAD_DIR", payloads)
    monkeypatch.setattr(executor_payload, "STORAGE", ("storage_runner.py",))
    monkeypatch.setattr(executor_payload, "SERVICE_DIR_PARENT", str(tmp_path / "service"))
    (tmp_path / "service").mkdir()
    return tmp_path


def _runner(node: Path, body: str, at_import: str = "") -> None:
    # like the real runner, the body runs only as the script: the dispatch's start check imports the module
    (node / "payloads" / "storage_runner.py").write_text(
        at_import + "if __name__ == '__main__':\n" + textwrap.indent(body or "pass\n", "    ")
    )


async def _run_locally(command: str, check: bool = False, input: str | None = None) -> SimpleNamespace:
    done = subprocess.run(["sh", "-c", command.replace("/usr/bin/docker", "true")], input=input, capture_output=True, text=True)
    if check and done.returncode:
        raise RuntimeError(f"exit {done.returncode}")
    return SimpleNamespace(exit_status=done.returncode, stdout=done.stdout, stderr=done.stderr)


def _wait_for(path: Path, gone: bool = False, seconds: float = 10.0) -> None:

    deadline = time.time() + seconds
    while path.exists() is gone:
        assert time.time() < deadline, f"{path} {'still there' if gone else 'never appeared'}"
        time.sleep(0.05)


def test_a_dispatch_with_no_live_run_removes_the_stale_helper_then_hands_the_runner_its_spec_on_stdin_only(
    node: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the spec carries the repository credentials: it reaches the runner through the launch's stdin, never a file
    import asyncio as aio
    import json

    runs = node / "runs"
    _runner(node, f"import sys\nopen({str(runs)!r}, 'a').write(sys.stdin.read())\n")
    steps: list[str] = []
    seen_on_disk: list[str] = []

    async def run(command: str, check: bool = False, input: str | None = None) -> SimpleNamespace:
        steps.extend(s for s, hit in (("helper", "docker rm -f" in command), ("launch", "IFS= read -r S" in command)) if hit)
        result = await _run_locally(command, check, input)
        seen_on_disk.extend(p.read_text() for p in node.glob("*.json"))
        return result

    spec = {"engine": "restic", "repository": {"password": "restic-test"}}
    aio.run(storage_operations.start_storage_operation(
        SimpleNamespace(run=run, start_sftp_client=None), sys.executable, OPERATION_ID, spec,
        retain_terminal_artifacts=False,
    ))
    _wait_for(runs)
    assert steps == ["helper", "launch"]
    assert json.loads(runs.read_text()) == {**spec, "detach": True}
    assert set(seen_on_disk) <= {""}  # the launch marker at files.spec stays empty
