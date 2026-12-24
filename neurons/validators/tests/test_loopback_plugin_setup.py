import builtins
import contextlib
import fcntl
import io
import json
import math
import os
import re
import runpy
import shlex
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from services.docker_service import _LOOPBACK_PLUGIN_PROBED_SETUP_TIMEOUT_SECONDS
from services.loopback_plugin_setup import (
    LOOPBACK_PLUGIN_BUILDS,
    loopback_plugin_setup_command,
)


def _probe_proof(tmp_path: Path, plugin_id: str = "a" * 64, data_dir_suffix: str = "") -> str:
    # what the setup writes once its probe volume mounted: the pinned digest, the fake plugin's ID and Env
    env = [
        "DATA_DIR=/srv" + str(tmp_path) + "/vloopback-v3" + data_dir_suffix,
        "STATE_DIR=/srv/run/docker-volume-loopback-v3",
    ]
    return LOOPBACK_PLUGIN_BUILDS["vloopback:v3"].digest + " " + plugin_id + " " + json.dumps(env, separators=(",", ":"))


_FAKE_DOCKER = r"""
import json
import os
import sys
import time
from pathlib import Path

root = Path(__file__).parent
state_path = root / "state.json"


def save_state():
    # a test polls state.json while this runs: a plain write_text shows it an empty file for a moment
    temporary_path = state_path.with_name(f"state.{os.getpid()}.json")
    temporary_path.write_text(json.dumps(state))
    os.replace(temporary_path, state_path)


def hold(seconds):
    # on the virtual clock (_run_on_a_virtual_clock) a call declares how long it takes instead of sleeping, and
    # one its timeout cuts never returns, as when Python kills the client
    budget = os.environ.get("FAKE_DOCKER_TIMEOUT")
    if budget is None:
        time.sleep(seconds)
        return
    (root / "held").write_text(str(min(seconds, float(budget))))
    if seconds > float(budget):
        sys.exit(137)


def wait_for_release():
    # the concurrent-setup test releases the install once the second setup is blocked on the lock
    while not (root / "release").exists():
        time.sleep(0.01)


state = json.loads(state_path.read_text())
state["calls"].append(sys.argv[1:])
save_state()
containers = state.setdefault("containers", [])
if sys.argv[1] == "run":
    if state.get("run_hang"):
        # the daemon keeps the container once the client is killed by the script's timeout
        containers.append(sys.argv[sys.argv.index("--name") + 1])
        save_state()
        hold(30)
    sys.exit(state.get("run_exit", 0))
if sys.argv[1] == "rm":
    if sys.argv[-1] not in containers:
        print("Error: No such container: " + sys.argv[-1], file=sys.stderr)
        sys.exit(1)
    if state.get("rm_exit"):
        print("Error: cannot remove container", file=sys.stderr)
        sys.exit(1)
    containers.remove(sys.argv[-1])
    save_state()
    sys.exit(0)
if sys.argv[1] == "volume":
    if sys.argv[2] == "rm" and containers:
        print("Error: volume is in use", file=sys.stderr)
        sys.exit(1)
    # named volumes the daemon still knows, as {name: driver}: `volume rm` drops one, `ls` lists it
    volumes = state.setdefault("volumes", {})
    if sys.argv[2] == "rm" and not state.get("volume_rm_exit"):
        volumes.pop(sys.argv[-1], None)
        save_state()
    if sys.argv[2] == "ls":
        # `{{.Name}} {{.Driver}}`; volume_drivers are volumes of other names, listed by driver only
        listed = [f"other-{i} {driver}" for i, driver in enumerate(state.get("volume_drivers", []))]
        print("\n".join(listed + [name + " " + driver for name, driver in volumes.items()]))
    sys.exit(state.get("volume_" + sys.argv[2] + "_exit", 0))
action = sys.argv[2]
plugin_id = "a" * 64
generation = state["generation"]

def plugin():
    data_dir = "/srv" + str(root) + "/vloopback-" + generation
    if state.get("root_mismatch"):
        data_dir += "-wrong"
    env = ["DATA_DIR=" + data_dir, "STATE_DIR=/srv/run/docker-volume-loopback-" + generation]
    if state.get("duplicate_env"):
        env.append("DATA_DIR=/wrong")
    identity = "b" * 64 if state.get("enable_switch_id") and state.get("enabled") else plugin_id
    return {"Id": identity, "Enabled": state.get("enabled", False), "Settings": {"Env": env}}

if state.get(action + "_stderr"):
    print(state[action + "_stderr"], file=sys.stderr)
if action == "install" and state.get("install_leaves_nothing"):
    sys.exit(1)
if action == "install":
    if state.get("install_waits_for_release"):
        wait_for_release()
    hold(state.get("install_delay", 0))
    state["installed"] = True
    state["enabled"] = False
    folder = root / "plugins" / plugin_id
    folder.mkdir(exist_ok=True)
    (folder / "config.json").write_text(json.dumps({
        "Manifest": state["manifest"], "plugin": {"Id": state.get("saved_id", plugin_id)}}))
elif action == "enable" and not state.get("enable_exit"):
    state["enabled"] = True
elif action == "disable" and state.get("disable_hang"):
    hold(30)
elif action == "disable" and not state.get("disable_exit"):
    state["enabled"] = False
elif action == "rm" and not state.get("plugin_rm_exit"):
    state["installed"] = False
save_state()
if action == "inspect":
    if state.get("inspect_error"):
        print("permission denied", file=sys.stderr)
        sys.exit(1)
    if not state.get("installed"):
        print("Error response from daemon: No such plugin: " + sys.argv[3], file=sys.stderr)
        sys.exit(1)
    if sys.argv[3] == "--format":
        # what `{{.Id}} {{json .Settings.Env}}` prints: Go's json, no spaces
        print(plugin()["Id"] + " " + json.dumps(plugin()["Settings"]["Env"], separators=(",", ":")))
        sys.exit(0)
    print(json.dumps([plugin()]))
sys.exit(state.get(action + "_exit", 0))
"""


def _setup_arguments(
    tmp_path: Path,
    overrides: dict[str, str | int | bool],
    alias: str = "vloopback:v3",
    deadline_seconds: int = _LOOPBACK_PLUGIN_PROBED_SETUP_TIMEOUT_SECONDS,
) -> list[str]:
    # the real setup command's arguments, with the fake docker and tmp_path as the host
    tag, digest, generation = LOOPBACK_PLUGIN_BUILDS[alias]
    state = {"manifest": digest, "generation": generation, "calls": [], **overrides}
    (tmp_path / "state.json").write_text(json.dumps(state))
    plugin_dir = tmp_path / "plugins" / ("a" * 64)
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "config.json").write_text(
        json.dumps(
            {
                "Manifest": state.get("installed_manifest", state["manifest"]),
                "plugin": {"Id": state.get("saved_id", "a" * 64)},
            }
        )
    )
    docker = tmp_path / "docker"
    docker.write_text(f"#!{sys.executable}\n" + _FAKE_DOCKER)
    docker.chmod(0o700)
    arguments = shlex.split(loopback_plugin_setup_command(str(tmp_path), alias, deadline_seconds))
    arguments[0] = sys.executable
    arguments[3] = str(docker)
    arguments[-3] = ""
    arguments[-2] = str(tmp_path / "setup.lock")
    if arguments[-1]:
        arguments[-1] = str(tmp_path / "probe-ok")
        marker_content = {
            "current": _probe_proof(tmp_path).encode(),
            "another-install": _probe_proof(tmp_path, plugin_id="b" * 64).encode(),
            "another-data-dir": _probe_proof(tmp_path, data_dir_suffix="-moved").encode(),
            "old": b"sha256:" + b"0" * 64,
            "empty": b"",
            "binary": b"\xff",
        }
        if overrides.get("marker_before"):
            (tmp_path / "probe-ok").write_bytes(marker_content[str(overrides["marker_before"])])
    return arguments


def _plugin_calls(tmp_path: Path) -> list[list[str]]:
    calls = json.loads((tmp_path / "state.json").read_text())["calls"]
    return [call for call in calls if call[0] == "plugin"]


def _run_on_a_virtual_clock(arguments: list[str], *, lock_held_seconds: float = 0) -> SimpleNamespace:
    """Run the setup script in this process with time measured on a virtual clock (DAH-6959).

    The deadline tests are about the script's budget: on real time a loaded host spends that budget starting
    the fake docker's interpreters and the script takes another branch. Here every docker call advances the
    clock by what it declares (hold() in the fake), a call past its timeout raises TimeoutExpired, a wait on
    the setup lock takes lock_held_seconds, and the validator's `timeout` sends SIGTERM at the earliest moment
    it can (the deadline less the start the script allows for), so a script that overruns says so on stderr.
    """
    script, argv = arguments[2], arguments[3:]
    root = Path(argv[0]).parent
    start_seconds = int(re.search(r"^START_SECONDS = (\d+)$", script, re.M).group(1))
    sigterm_at = float(argv[6]) - start_seconds
    clock = SimpleNamespace(now=0.0)
    handlers: dict[int, Any] = {}

    def advance(seconds: float) -> None:
        if clock.now + seconds > sigterm_at and signal.SIGTERM in handlers:
            clock.now = sigterm_at
            handlers[signal.SIGTERM](signal.SIGTERM, None)
        clock.now += seconds

    def run(command: list[str], *, timeout: float | None = None, **_: Any) -> subprocess.CompletedProcess:
        # Only the virtual clock runs the fake Docker client in this interpreter.
        assert command[0] == argv[0] and os.access(command[0], os.X_OK)
        budget = str(math.inf if timeout is None else timeout)
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.object(sys, "argv", command.copy()),
            patch.dict(os.environ, FAKE_DOCKER_TIMEOUT=budget),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
            pytest.raises(SystemExit) as exit_status,
        ):
            runpy.run_path(command[0], run_name="__main__")
        result = subprocess.CompletedProcess(
            command, exit_status.value.code, out.getvalue(), err.getvalue()
        )
        held_file = root / "held"
        held = float(held_file.read_text()) if held_file.exists() else 0.0
        held_file.unlink(missing_ok=True)
        advance(held)
        if result.returncode == 137:
            raise subprocess.TimeoutExpired(command, timeout)
        return result

    def flock(_lock: Any, _operation: int) -> None:
        advance(lock_held_seconds)

    fakes = {
        "time": SimpleNamespace(monotonic=lambda: clock.now, sleep=advance),
        "subprocess": SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired),
        "signal": SimpleNamespace(SIGTERM=signal.SIGTERM, signal=handlers.__setitem__),
        "fcntl": SimpleNamespace(LOCK_EX=fcntl.LOCK_EX, flock=flock),
    }

    def import_fake(name: str, *args: Any, **kwargs: Any) -> Any:
        return fakes[name] if name in fakes else builtins.__import__(name, *args, **kwargs)

    stdout, stderr = io.StringIO(), io.StringIO()
    returncode = 0
    real_argv = sys.argv
    sys.argv = ["-c", *argv]
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exec(script, {"__name__": "__main__", "__builtins__": {**vars(builtins), "__import__": import_fake}})
    except SystemExit as exit_:
        returncode = exit_.code if isinstance(exit_.code, int) else 1
    finally:
        sys.argv = real_argv
    return SimpleNamespace(returncode=returncode, stdout=stdout.getvalue(), stderr=stderr.getvalue(), elapsed=clock.now)


@pytest.mark.asyncio
@pytest.mark.parametrize("alias", ["vloopback:v2", "vloopback:v3"])
@pytest.mark.parametrize(
    "overrides, success, installs, enables",
    [
        ({}, True, 1, 1),
        ({"install_exit": 1}, True, 1, 1),
        ({"installed": True, "enabled": True}, True, 0, 0),
        ({"installed": True, "enabled": False}, True, 0, 1),
        ({"manifest": "sha256:" + "0" * 64}, False, 1, 0),
        ({"root_mismatch": True}, False, 1, 0),
        ({"duplicate_env": True}, False, 1, 0),
        ({"saved_id": "wrong"}, False, 1, 0),
        ({"enable_exit": 1}, False, 1, 1),
        ({"enable_switch_id": True}, False, 1, 1),
        ({"inspect_error": True}, False, 0, 0),
    ],
)
async def test_setup_verifies_download_before_enable_and_preserves_existing_plugins(
    tmp_path: Path,
    alias: str,
    overrides: dict[str, str | int | bool],
    success: bool,
    installs: int,
    enables: int,
) -> None:
    # Arrange: execute the real remote script against a stateful Docker command fixture.
    arguments = _setup_arguments(tmp_path, overrides, alias)

    # Act
    result = _run_on_a_virtual_clock(arguments)

    # Assert: no unverified binary runs and no existing plugin or volume is removed.
    calls = _plugin_calls(tmp_path)
    assert (result.returncode == 0) is success, result.stderr
    assert sum(call[1] == "install" for call in calls) == installs
    assert sum(call[1] == "enable" for call in calls) == enables
    assert not any(call[1] in ("rm", "disable", "set") for call in calls)
    all_calls = json.loads((tmp_path / "state.json").read_text())["calls"]
    if alias == "vloopback:v2":
        # v2 is set up exactly as before this generation existed: no probe volume, no container
        assert all(call[0] == "plugin" for call in all_calls)
    for call in calls:
        if call[1] == "install":
            assert "--disable" in call and "@sha256:" not in " ".join(call)
        elif call[1] == "enable":
            assert call[2] == "a" * 64


@pytest.mark.parametrize(
    "overrides, reason",
    [
        (
            {"install_leaves_nothing": True,
             "install_stderr": "Error response from daemon: Get https://bot:hunter2@registry.example/v2/:\n  unauthorized"},
            "installation did not produce a plugin: Error response from daemon: "
            "Get https://registry.example/v2/: unauthorized",
        ),
        (
            {"enable_exit": 1, "enable_stderr": "Error response from daemon: dial unix plugin.sock: connect refused"},
            "verified plugin remains disabled: Error response from daemon: dial unix plugin.sock: connect refused",
        ),
        (
            {"install_leaves_nothing": True,
             "install_stderr": 'Get "https://blobs.example/b/l?X-Amz-Signature=hunter2&X-Amz-Expires=60": EOF'},
            'installation did not produce a plugin: Get "https://blobs.example/b/l": EOF',
        ),
        (
            {"enable_exit": 1, "enable_stderr": "pull https://u:hunter2@blobs.example/b/l?sig=hunter2#hunter2 failed"},
            "verified plugin remains disabled: pull https://blobs.example/b/l failed",
        ),
        (
            {"install_leaves_nothing": True,
             "install_stderr": "Get https://bot:hun@ter2@registry.example/v2/: unauthorized"},
            "installation did not produce a plugin: Get https://registry.example/v2/: unauthorized",
        ),
        (
            {"enable_exit": 1, "enable_stderr": "pull https://u:hun/ter2@blobs.example/b/l failed"},
            "verified plugin remains disabled: pull https://blobs.example/b/l failed",
        ),
    ],
)
def test_setup_failure_carries_docker_s_own_reason_without_credentials(tmp_path: Path, overrides, reason) -> None:
    # Arrange
    arguments = _setup_arguments(tmp_path, overrides)

    # Act
    result = subprocess.run(arguments, capture_output=True, text=True, timeout=20)

    # Assert
    assert result.returncode == 1
    assert result.stderr.strip() == reason
    assert "hunter2" not in result.stderr and "ter2" not in result.stderr
