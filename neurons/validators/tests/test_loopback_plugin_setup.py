import asyncio
import builtins
import contextlib
import fcntl
import io
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from services.docker_service import _LOOPBACK_PLUGIN_PROBED_SETUP_TIMEOUT_SECONDS
from services.loopback_plugin_setup import (
    _SETUP_SCRIPT,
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
        os._exit(137)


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
    # root_mismatch_installed: the plugin found installed was set up under an earlier data root; a reinstall fixes it
    if state.get("root_mismatch") or state.get("root_mismatch_installed"):
        data_dir = "/srv" + str(root) + "/earlier-root/vloopback-" + generation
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
    state.pop("root_mismatch_installed", None)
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
        env = {**os.environ, "FAKE_DOCKER_TIMEOUT": str(math.inf if timeout is None else timeout)}
        result = subprocess.run(command, capture_output=True, text=True, env=env)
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides, success, mounts, disables",
    [
        ({}, True, 1, 0),
        ({"installed": True, "enabled": False}, True, 1, 0),
        ({"installed": True, "enabled": True}, True, 1, 0),
        ({"installed": True, "enabled": True, "marker_before": "current"}, True, 0, 0),
        ({"installed": True, "enabled": True, "marker_before": "old"}, True, 1, 0),
        ({"installed": True, "enabled": True, "marker_before": "another-install"}, True, 1, 0),
        ({"installed": True, "enabled": True, "marker_before": "another-data-dir"}, True, 1, 0),
        ({"marker_before": "current"}, True, 1, 0),
        ({"run_exit": 1}, False, 1, 1),
        ({"volume_create_exit": 1}, False, 0, 1),
        ({"run_exit": 1, "disable_exit": 1}, False, 1, 3),
    ],
    ids=[
        "fresh",
        "disabled",
        "enabled-unprobed",
        "enabled-probed",
        "enabled-probed-as-old-build",
        "enabled-probed-as-another-install",
        "enabled-probed-in-another-data-dir",
        "absent-with-a-current-marker",
        "mount-refused",
        "create-refused",
        "mount-refused-disable-refused",
    ],
)
async def test_setup_mounts_a_probe_volume_before_handing_out_v3_and_disables_it_when_the_host_refuses(
    tmp_path: Path,
    overrides: dict[str, str | int | bool],
    success: bool,
    mounts: int,
    disables: int,
) -> None:
    # a host that refuses the direct-I/O loop (kernel, data-root filesystem) fails at Mount, which
    # install and enable never reach: the plugin must not stay enabled there, or every create and
    # the backend's health check would pick it (review, 27.10). A plugin found enabled is probed
    # too unless the marker of a passed probe is there (a probe the validator's deadline cut short
    # left the plugin enabled; reread, 27.10). The marker holds the pinned digest and the plugin's ID
    # and Env: one left by an earlier build, by an installation since removed or for another data
    # directory proves nothing about this one, which is probed and the marker rewritten once it
    # mounts (review, 30.10)
    arguments = _setup_arguments(tmp_path, overrides)

    result = _run_on_a_virtual_clock(arguments)

    calls = json.loads((tmp_path / "state.json").read_text())["calls"]
    assert (result.returncode == 0) is success, result.stderr
    runs = [call for call in calls if call[0] == "run"]
    assert len(runs) == mounts
    assert all("lium-loopback-probe-v3:/mnt" in call and "--network" in call for call in runs)
    creates = [call for call in calls if call[:2] == ["volume", "create"]]
    removes = [call for call in calls if call[:2] == ["volume", "rm"]]
    assert len(creates) == (1 if mounts or "volume_create_exit" in overrides else 0)
    # leftovers of an earlier probe go before the create, the probe's own after it
    assert len(removes) == 2 * len(creates)
    assert all(
        call[3:5] == ["vloopback:v3", "-o"] and call[-1] == "lium-loopback-probe-v3"
        for call in creates
    )
    assert sum(call[:2] == ["plugin", "disable"] for call in calls) == disables
    assert all("size=1g" in call and "sparse=true" in call for call in creates)
    assert (tmp_path / "probe-ok").exists() is success
    if success:
        assert (tmp_path / "probe-ok").read_text() == _probe_proof(tmp_path)
    if not success:
        assert "probe volume" in result.stderr
        if overrides.get("disable_exit"):
            assert "could not be disabled" in result.stderr
        else:
            assert json.loads((tmp_path / "state.json").read_text())["enabled"] is False


@pytest.mark.parametrize("disable_exit", [0, 1], ids=["disable-ok", "disable-refused"])
@pytest.mark.parametrize("run_exit", [0, 1], ids=["probe-ok", "probe-failed"])
@pytest.mark.parametrize("marker_before", ["empty", "old", "binary", "current"])
def test_setup_removes_a_marker_of_another_build_before_it_can_fail(
    tmp_path: Path, marker_before: str, run_exit: int, disable_exit: int
) -> None:
    # Arrange: the backend's health check tests the marker's existence only. Were a marker of an
    # earlier build left while this build's probe fails and the plugin cannot be disabled (volumes
    # keep it busy), the validator would rent on v2 while the backend checks v3 (reread, 29.10)
    overrides: dict[str, str | int | bool] = {
        "installed": True, "enabled": True, "marker_before": marker_before,
        "run_exit": run_exit, "disable_exit": disable_exit,
    }
    arguments = _setup_arguments(tmp_path, overrides)

    # Act
    result = _run_on_a_virtual_clock(arguments)

    # Assert
    probed = marker_before != "current"
    assert (result.returncode == 0) is (not probed or run_exit == 0), result.stderr
    marker = tmp_path / "probe-ok"
    if result.returncode == 0:
        assert marker.read_text() == _probe_proof(tmp_path)
    else:
        assert not marker.exists()
        assert ("could not be disabled" in result.stderr) is bool(disable_exit)


def test_setup_reclaims_a_probe_container_an_earlier_setup_abandoned(tmp_path: Path) -> None:
    # Arrange: a setup killed before its cleanup left the probe container (`created`, never exits)
    # holding the probe volume. The next setup must reclaim both before it probes, and never write
    # the marker while they stay (reread, 29.10)
    arguments = _setup_arguments(tmp_path, {"containers": ["lium-loopback-probe-v3"]})

    # Act: two setups, as two rents would run them
    results = [_run_on_a_virtual_clock(arguments) for _ in range(2)]

    # Assert: the first reclaims and probes, the second finds the marker and skips
    state = json.loads((tmp_path / "state.json").read_text())
    assert [result.returncode for result in results] == [0, 0], [result.stderr for result in results]
    assert state["containers"] == []
    assert (tmp_path / "probe-ok").read_text() == _probe_proof(tmp_path)
    calls = state["calls"]
    assert sum(call[0] == "run" for call in calls) == 1
    first_rm = next(i for i, call in enumerate(calls) if call[:2] == ["rm", "-f"])
    first_create = next(i for i, call in enumerate(calls) if call[:2] == ["volume", "create"])
    assert first_rm < first_create
    assert all(call[-1] == "lium-loopback-probe-v3" for call in calls if call[:2] == ["rm", "-f"])


def test_setup_fails_without_a_marker_when_an_abandoned_probe_container_cannot_be_removed(
    tmp_path: Path,
) -> None:
    # Arrange: the abandoned container refuses `docker rm -f`, so its volume stays in use
    arguments = _setup_arguments(tmp_path, {"containers": ["lium-loopback-probe-v3"], "rm_exit": 1})

    # Act
    result = _run_on_a_virtual_clock(arguments)

    # Assert: a leftover is a setup error, not a warning, and no proof is written over it
    state = json.loads((tmp_path / "state.json").read_text())
    assert result.returncode == 1
    assert "an earlier probe left container lium-loopback-probe-v3, volume lium-loopback-probe-v3" in result.stderr
    assert not (tmp_path / "probe-ok").exists()
    assert not any(call[0] == "run" for call in state["calls"])
    # and the plugin stays on: turned off now, it would keep the probe's mount lease for good (DAH-7237)
    assert "kept enabled: the probe left container lium-loopback-probe-v3, volume lium-loopback-probe-v3" in result.stderr
    assert state["enabled"] is True


def test_setup_removes_a_probe_container_its_timeout_cut_off_before_its_volume(tmp_path: Path) -> None:
    # Arrange: the probe's `sync` outlives the script's per-command timeout. Python kills the docker
    # client, the daemon keeps the container with the volume attached: unless the container goes
    # first, the volume stays in use and the plugin cannot be disabled, and every retry adds a
    # container (review, 29.10)
    arguments = _setup_arguments(tmp_path, {"run_hang": True})
    arguments[2] = _SETUP_SCRIPT.replace("PROBE_SECONDS = 60", "PROBE_SECONDS = 1")

    # Act: two attempts, as two rents would retry the setup
    results = [_run_on_a_virtual_clock(arguments) for _ in range(2)]

    # Assert
    state = json.loads((tmp_path / "state.json").read_text())
    for result in results:
        assert result.returncode == 1
        assert "docker run --rm timed out" in result.stderr
        assert "could not be disabled" not in result.stderr
    assert state["containers"] == []
    assert state["enabled"] is False
    assert not (tmp_path / "probe-ok").exists()
    calls = state["calls"]
    runs = [i for i, call in enumerate(calls) if call[0] == "run"]
    assert len(runs) == 2
    for run in runs:
        assert calls[run][calls[run].index("--name") + 1] == "lium-loopback-probe-v3"
        after = calls[run + 1 :]
        container_rm = next(i for i, call in enumerate(after) if call[:2] == ["rm", "-f"])
        volume_rm = next(i for i, call in enumerate(after) if call[:2] == ["volume", "rm"])
        assert container_rm < volume_rm


def test_setup_replaces_an_earlier_v3_build_that_owns_no_volumes(tmp_path: Path) -> None:
    # Arrange: a staging node probed the earlier pinned v3 build (lium7); lium8 is pinned now
    old_digest = "sha256:" + "0" * 64
    arguments = _setup_arguments(
        tmp_path,
        {"installed": True, "enabled": True, "installed_manifest": old_digest, "marker_before": "old"},
    )

    # Act
    result = _run_on_a_virtual_clock(arguments)

    # Assert: the old build goes, the pinned one is installed, verified and probed
    assert result.returncode == 0, result.stderr
    plugin_actions = [call[1] for call in _plugin_calls(tmp_path)]
    assert plugin_actions[plugin_actions.index("disable") :].count("install") == 1
    assert plugin_actions.index("disable") < plugin_actions.index("rm") < plugin_actions.index("install")
    assert (tmp_path / "probe-ok").read_text() == _probe_proof(tmp_path)


def test_setup_replaces_an_earlier_v3_build_whose_only_volume_is_an_abandoned_probe(tmp_path: Path) -> None:
    # Arrange: a setup on the earlier build was killed before its cleanup, so its probe volume is the
    # only volume left on that build; the cleanup that reclaims it runs only after the replacement
    arguments = _setup_arguments(
        tmp_path,
        {
            "installed": True, "enabled": True, "installed_manifest": "sha256:" + "0" * 64,
            "marker_before": "old", "volumes": {"lium-loopback-probe-v3": "vloopback:v3"},
        },
    )

    # Act
    result = _run_on_a_virtual_clock(arguments)

    # Assert: the abandoned probe does not pin the host to the earlier build
    assert result.returncode == 0, result.stderr
    plugin_actions = [call[1] for call in _plugin_calls(tmp_path)]
    assert plugin_actions.index("rm") < plugin_actions.index("install")
    assert json.loads((tmp_path / "state.json").read_text())["volumes"] == {}
    assert (tmp_path / "probe-ok").read_text() == _probe_proof(tmp_path)


def test_setup_keeps_an_earlier_v3_build_that_still_owns_volumes(tmp_path: Path) -> None:
    # Arrange: a rental volume still lives on the earlier build
    arguments = _setup_arguments(
        tmp_path,
        {
            "installed": True, "enabled": True, "installed_manifest": "sha256:" + "0" * 64,
            "marker_before": "old", "volume_drivers": ["local", "vloopback:v3"],
        },
    )

    # Act
    result = _run_on_a_virtual_clock(arguments)

    # Assert: nothing is disabled, removed or installed; the host falls back until the volumes drain
    assert result.returncode == 1
    assert "still owns volumes" in result.stderr
    assert [call[1] for call in _plugin_calls(tmp_path)] == ["inspect"]
    assert not (tmp_path / "probe-ok").exists()


def test_setup_replaces_a_v3_plugin_installed_under_an_earlier_data_root_that_owns_no_volumes(tmp_path: Path) -> None:
    # Arrange: this build, installed before Docker's data root moved: every setup refused its directories (29 Nov,
    # 2 prod hosts on v2 every create)
    (tmp_path / "earlier-root" / "vloopback-v3").mkdir(parents=True)
    arguments = _setup_arguments(
        tmp_path, {"installed": True, "enabled": True, "root_mismatch_installed": True, "marker_before": "old"}
    )

    # Act
    result = _run_on_a_virtual_clock(arguments)

    # Assert: removed, installed again for this root, verified and probed
    assert result.returncode == 0, result.stderr
    plugin_actions = [call[1] for call in _plugin_calls(tmp_path)]
    assert plugin_actions.index("disable") < plugin_actions.index("rm") < plugin_actions.index("install")
    assert (tmp_path / "probe-ok").read_text() == _probe_proof(tmp_path)


def test_setup_keeps_a_v3_plugin_of_an_earlier_data_root_that_still_owns_volumes(tmp_path: Path) -> None:
    # Arrange: a rental volume still lives on it
    (tmp_path / "earlier-root" / "vloopback-v3").mkdir(parents=True)
    arguments = _setup_arguments(
        tmp_path,
        {"installed": True, "enabled": True, "root_mismatch_installed": True, "volume_drivers": ["vloopback:v3"]},
    )

    # Act
    result = _run_on_a_virtual_clock(arguments)

    # Assert: nothing is disabled, removed or installed; new volumes fall back until it drains
    assert result.returncode == 1
    assert "still owns volumes" in result.stderr
    assert [call[1] for call in _plugin_calls(tmp_path)] == ["inspect"]


def test_setup_keeps_a_v3_plugin_whose_earlier_data_root_folder_is_missing(tmp_path: Path) -> None:
    # Arrange: the earlier root's filesystem is unmounted, so its volumes are neither listed nor in a folder
    # (review, 29.11: replacing the plugin lost the original volume after a remount)
    arguments = _setup_arguments(tmp_path, {"installed": True, "enabled": True, "root_mismatch_installed": True})

    # Act
    result = _run_on_a_virtual_clock(arguments)

    # Assert: nothing is disabled, removed or installed; new volumes fall back to v2
    assert result.returncode == 1
    assert "data directory under an earlier Docker data root is missing" in result.stderr
    assert [call[1] for call in _plugin_calls(tmp_path)] == ["inspect"]


def test_v2_setup_never_replaces_a_plugin_of_an_earlier_data_root(tmp_path: Path) -> None:
    arguments = _setup_arguments(
        tmp_path, {"installed": True, "enabled": True, "root_mismatch_installed": True}, "vloopback:v2"
    )

    result = _run_on_a_virtual_clock(arguments)

    assert result.returncode == 1
    assert "do not match this Docker data root" in result.stderr
    assert [call[1] for call in _plugin_calls(tmp_path)] == ["inspect"]


def test_v2_setup_never_replaces_a_plugin_of_another_build(tmp_path: Path) -> None:
    # Arrange
    arguments = _setup_arguments(
        tmp_path, {"installed": True, "enabled": True, "manifest": "wrong"}, "vloopback:v2"
    )

    # Act
    result = _run_on_a_virtual_clock(arguments)

    # Assert
    assert result.returncode == 1
    assert "does not match the pinned digest" in result.stderr
    assert [call[1] for call in _plugin_calls(tmp_path)] == ["inspect"]


def test_setup_reports_a_disable_that_times_out_after_a_failed_probe(tmp_path: Path) -> None:
    # Arrange: the probe mount fails, then the daemon hangs on every disable
    arguments = _setup_arguments(tmp_path, {"run_exit": 1, "disable_hang": True})
    arguments[2] = _SETUP_SCRIPT.replace("DISABLE_TRY_SECONDS = 10", "DISABLE_TRY_SECONDS = 1")

    # Act
    result = _run_on_a_virtual_clock(arguments)

    # Assert: bounded retries, then both reasons reach stderr
    assert result.returncode == 1
    assert "probe volume mount failed" in result.stderr
    assert "could not be disabled" in result.stderr
    assert sum(call[1] == "disable" for call in _plugin_calls(tmp_path)) == 3
    assert not (tmp_path / "probe-ok").exists()



_PROBE_FAILURES: list[Any] = [
    pytest.param({"run_exit": 1}, "probe volume mount failed", id="mount-refused"),
    pytest.param({"volume_create_exit": 1}, "probe volume create failed", id="create-refused"),
    pytest.param(
        {"containers": ["lium-loopback-probe-v3"], "rm_exit": 1}, "an earlier probe left", id="leftover-probe"
    ),
    pytest.param({"run_hang": True, "probe_seconds": 1}, "docker run --rm timed out", id="probe-timed-out"),
]


def _run_failing_probe(
    tmp_path: Path, overrides: dict[str, Any], lock_held_seconds: float = 0, **state: Any
) -> subprocess.CompletedProcess:
    overrides = dict(overrides)
    probe_seconds = overrides.pop("probe_seconds", None)
    arguments = _setup_arguments(tmp_path, {"installed": True, "enabled": True, **overrides, **state})
    if probe_seconds:
        arguments[2] = _SETUP_SCRIPT.replace("PROBE_SECONDS = 60", f"PROBE_SECONDS = {probe_seconds}")
    return _run_on_a_virtual_clock(arguments, lock_held_seconds=lock_held_seconds)


@pytest.mark.parametrize(
    "owner",
    [
        pytest.param({"data_files": ["volume_rental"]}, id="disk-file-in-data-dir"),
        pytest.param({"volumes": {"volume_rental": "vloopback:v3"}}, id="listed-by-alias"),
        pytest.param({"volumes": {"volume_rental": "a" * 64}}, id="listed-by-id"),
        pytest.param({"volumes": {"volume_rental": "a" * 12}}, id="listed-by-short-id"),
    ],
)
@pytest.mark.parametrize(("failure", "reason"), _PROBE_FAILURES)
def test_a_failed_probe_never_disables_a_v3_plugin_that_owns_volumes(
    tmp_path: Path, failure: dict[str, Any], reason: str, owner: dict[str, Any]
) -> None:
    # Arrange: an enabled v3 without the marker (it lives on tmpfs, so a reboot drops it) still holds a
    # rental's disk. A disabled plugin hides its volumes, and Docker let a plain disable through while
    # volumes existed (its refcounts are not restored after a daemon restart): that rental's restart then
    # found no disk (DAH-7217)
    for name in owner.get("data_files", []):
        (tmp_path / "vloopback-v3").mkdir(exist_ok=True)
        (tmp_path / "vloopback-v3" / name).write_bytes(b"")
    state = {"volumes": owner["volumes"]} if "volumes" in owner else {}

    # Act
    result = _run_failing_probe(tmp_path, failure, **state)

    # Assert: setup fails and hands nothing out, the plugin stays enabled, the reason says why
    assert result.returncode == 1
    assert reason in result.stderr
    assert "kept enabled: the plugin owns 1 volume(s)" in result.stderr
    assert not any(call[1] == "disable" for call in _plugin_calls(tmp_path))
    assert json.loads((tmp_path / "state.json").read_text())["enabled"] is True
    assert not (tmp_path / "probe-ok").exists()


@pytest.mark.parametrize(("failure", "reason"), [p for p in _PROBE_FAILURES if p.id != "leftover-probe"])
def test_a_failed_probe_disables_a_v3_plugin_that_owns_no_volume(
    tmp_path: Path, failure: dict[str, Any], reason: str
) -> None:
    # Arrange: only the probe's own volume (and its disk file) and volumes of other drivers are on the host
    (tmp_path / "vloopback-v3").mkdir()
    (tmp_path / "vloopback-v3" / "lium-loopback-probe-v3").write_bytes(b"")
    (tmp_path / "vloopback-v3" / "a-folder").mkdir()

    # Act
    result = _run_failing_probe(tmp_path, failure, volume_drivers=["local", "vloopback:v2"])

    # Assert: disabled as before, so the backend's health check and new volumes use the older plugin
    assert result.returncode == 1
    assert reason in result.stderr
    assert "kept enabled" not in result.stderr
    assert sum(call[1] == "disable" for call in _plugin_calls(tmp_path)) == 1
    assert json.loads((tmp_path / "state.json").read_text())["enabled"] is False


def test_a_leftover_probe_beside_real_volumes_never_disables_the_plugin(tmp_path: Path) -> None:
    # Arrange: what the node showed: a probe volume an earlier setup left that cannot be removed, next to
    # the disks of two rentals, one of them running
    (tmp_path / "vloopback-v3").mkdir()
    for name in ("lium-loopback-probe-v3", "volume_stopped", "volume_running"):
        (tmp_path / "vloopback-v3" / name).write_bytes(b"")

    # Act
    result = _run_failing_probe(
        tmp_path, {"volume_rm_exit": 1}, volumes={"lium-loopback-probe-v3": "vloopback:v3"}
    )

    # Assert
    assert result.returncode == 1
    assert "an earlier probe left volume lium-loopback-probe-v3" in result.stderr
    assert "kept enabled: the plugin owns 3 volume(s)" in result.stderr
    assert not any(call[1] == "disable" for call in _plugin_calls(tmp_path))
    assert json.loads((tmp_path / "state.json").read_text())["enabled"] is True


@pytest.mark.parametrize(
    ("leftover", "kept", "lock_held_seconds"),
    [
        pytest.param({"containers": ["lium-loopback-probe-v3"], "rm_exit": 1},
                     "the probe left container lium-loopback-probe-v3, volume lium-loopback-probe-v3", 0,
                     id="container-and-volume"),
        pytest.param({"volume_rm_exit": 1, "volumes": {"lium-loopback-probe-v3": "vloopback:v3"}},
                     "the plugin owns 1 volume(s)", 0, id="volume-the-plugin-calls-in-use"),
        # lock held 70 s of 150: the probe window (150 - 88 = 62 s) is gone before this run's cleanup, so only
        # Docker's listing shows the volume an earlier setup left
        pytest.param({"containers": ["lium-loopback-probe-v3"], "volumes": {"lium-loopback-probe-v3": "vloopback:v3"}},
                     "the plugin owns 1 volume(s)", 70, id="another-setup-held-the-lock-past-the-probe-window"),
    ],
)
def test_a_probe_that_cannot_be_removed_keeps_the_plugin_enabled_with_no_other_volume(
    tmp_path: Path, leftover: dict[str, Any], kept: str, lock_held_seconds: float
) -> None:
    # Arrange: the node's state before any rental: the plugin refuses to remove its probe volume as still in
    # use. Turned off then, the plugin would keep that lease, and every later probe would fail the same way
    result = _run_failing_probe(tmp_path, leftover, lock_held_seconds)

    # Assert: kept on, not handed out, and the reason names what was left
    assert result.returncode == 1
    assert "kept enabled: " + kept in result.stderr
    assert not any(call[1] == "disable" for call in _plugin_calls(tmp_path))
    assert json.loads((tmp_path / "state.json").read_text())["enabled"] is True
    assert not (tmp_path / "probe-ok").exists()


def test_a_probe_disk_file_no_cleanup_removed_keeps_the_plugin_enabled_when_docker_does_not_list_it(
    tmp_path: Path,
) -> None:
    # Arrange: another setup held the lock past the probe window, so this run never reaches its cleanup.
    # The probe's disk file an earlier setup left is still in the plugin's folder, but Docker does not list
    # the probe volume: the file alone may hold the plugin's lease
    (tmp_path / "vloopback-v3").mkdir()
    (tmp_path / "vloopback-v3" / "lium-loopback-probe-v3").write_bytes(b"")

    # Act
    result = _run_failing_probe(tmp_path, {}, lock_held_seconds=70)

    # Assert: counted as an owned volume, so the plugin is not turned off
    assert result.returncode == 1
    assert "kept enabled: the plugin owns 1 volume(s)" in result.stderr
    assert not any(call[1] == "disable" for call in _plugin_calls(tmp_path))
    assert json.loads((tmp_path / "state.json").read_text())["enabled"] is True


def test_a_failed_probe_keeps_the_plugin_enabled_when_its_volumes_cannot_be_listed(tmp_path: Path) -> None:
    # Arrange: the daemon refuses the listing, so setup cannot tell whether a rental's disk is on the plugin
    result = _run_failing_probe(tmp_path, {"run_exit": 1, "volume_ls_exit": 1})

    # Assert: the safe side is to keep it enabled and not hand it out
    assert result.returncode == 1
    assert "kept enabled, cannot list the volumes" in result.stderr
    assert not any(call[1] == "disable" for call in _plugin_calls(tmp_path))
    assert not (tmp_path / "probe-ok").exists()


@pytest.mark.parametrize(
    "earlier_root",
    [pytest.param(False, id="this-data-root"), pytest.param(True, id="an-earlier-docker-data-root")],
)
def test_setup_keeps_a_disabled_earlier_v3_build_whose_disk_files_are_still_there(
    tmp_path: Path, earlier_root: bool
) -> None:
    # Arrange: Docker lists no volume of a disabled plugin, but the data directory it was set up with still
    # holds a disk, also when Docker has since moved to another data root (the fake's "earlier-root" DATA_DIR)
    data_dir = tmp_path / ("earlier-root/vloopback-v3" if earlier_root else "vloopback-v3")
    data_dir.mkdir(parents=True)
    (data_dir / "volume_rental").write_bytes(b"")
    arguments = _setup_arguments(
        tmp_path,
        {"installed": True, "installed_manifest": "sha256:" + "0" * 64, "marker_before": "old",
         "root_mismatch": earlier_root},
    )

    # Act
    result = _run_on_a_virtual_clock(arguments)

    # Assert: the earlier build is not removed
    assert result.returncode == 1
    assert "still owns volumes" in result.stderr
    assert [call[1] for call in _plugin_calls(tmp_path)] == ["inspect"]


def _script_with_one_second_cleanup_and_disable_tries() -> str:
    return _SETUP_SCRIPT.replace("CLEANUP_SECONDS = 10", "CLEANUP_SECONDS = 1").replace(
        "DISABLE_TRY_SECONDS = 10", "DISABLE_TRY_SECONDS = 1"
    )


def test_setup_whose_install_took_most_of_the_deadline_reports_a_hung_disable_inside_it(tmp_path: Path) -> None:
    # Arrange: the install eats into the validator's deadline, the probe never returns and the daemon
    # hangs on every disable (review, 30.10: the probe's budget started after install and enable, so the
    # deadline cut the disable tries and stderr only said the setup was cut short). The reserve is 16 s
    # with 1 s cleanups and disable tries, so 2 s of install leaves the probe about 2 s
    deadline_seconds = 20
    arguments = _setup_arguments(
        tmp_path, {"install_delay": 2, "run_hang": True, "disable_hang": True}, deadline_seconds=deadline_seconds
    )
    arguments[2] = _script_with_one_second_cleanup_and_disable_tries()

    # Act
    result = _run_on_a_virtual_clock(arguments)

    # Assert: every disable try ran and both reasons reached stderr before the deadline
    assert result.elapsed < deadline_seconds
    assert "cut short" not in result.stderr
    assert result.returncode == 1
    assert "docker run --rm timed out" in result.stderr
    assert "could not be disabled" in result.stderr
    assert sum(call[1] == "disable" for call in _plugin_calls(tmp_path)) == 3
    assert not (tmp_path / "probe-ok").exists()


def test_setup_with_no_time_left_to_probe_never_enables_the_plugin(tmp_path: Path) -> None:
    # Arrange: the install outlasts what the deadline leaves before the 16 s reserve and the daemon would
    # hang on every disable (review, 30.10: an enable the probe had no time for left a disable to the deadline)
    deadline_seconds = 20
    arguments = _setup_arguments(
        tmp_path, {"install_delay": 6, "disable_hang": True}, deadline_seconds=deadline_seconds
    )
    arguments[2] = _script_with_one_second_cleanup_and_disable_tries()

    # Act
    result = _run_on_a_virtual_clock(arguments)

    # Assert: the install is cut where the reserve begins and nothing is enabled, so nothing needs disabling
    state = json.loads((tmp_path / "state.json").read_text())
    assert result.elapsed < deadline_seconds - 10
    assert result.returncode == 1
    assert "too little of the validator's deadline left to probe" in result.stderr
    assert [call[1] for call in _plugin_calls(tmp_path) if call[1] in ("enable", "disable")] == []
    assert not any(call[0] == "run" for call in state["calls"])
    assert state.get("enabled", False) is False
    assert not (tmp_path / "probe-ok").exists()


def test_setup_whose_lock_wait_ate_the_reserve_stops_hung_disables_before_the_deadline(tmp_path: Path) -> None:
    # Arrange: an enabled v3 that was never probed, another setup holding the lock for 12 of the 20 s and a
    # daemon that hangs on every disable: the reserve is gone, the three disable tries no longer fit
    deadline_seconds = 20
    arguments = _setup_arguments(
        tmp_path, {"installed": True, "enabled": True, "disable_hang": True}, deadline_seconds=deadline_seconds
    )
    arguments[2] = _script_with_one_second_cleanup_and_disable_tries()

    # Act
    result = _run_on_a_virtual_clock(arguments, lock_held_seconds=12)
    stderr = result.stderr

    # Assert: the disable tries stop before the validator's `timeout` would, and both reasons reach stderr
    assert result.elapsed < deadline_seconds
    assert "cut short" not in stderr
    assert result.returncode == 1
    assert "too little of the validator's deadline left to probe" in stderr
    assert "could not be disabled" in stderr
    assert 0 < sum(call[1] == "disable" for call in _plugin_calls(tmp_path)) < 3
    assert not (tmp_path / "probe-ok").exists()


def test_setup_reports_a_probe_that_ran_out_of_its_budget_and_a_disable_that_hung(tmp_path: Path) -> None:
    # Arrange: the probe never returns, then the daemon hangs on every disable
    arguments = _setup_arguments(tmp_path, {"run_hang": True, "disable_hang": True})
    arguments[2] = _SETUP_SCRIPT.replace("PROBE_SECONDS = 60", "PROBE_SECONDS = 1").replace(
        "DISABLE_TRY_SECONDS = 10", "DISABLE_TRY_SECONDS = 1"
    )

    # Act
    result = _run_on_a_virtual_clock(arguments)

    # Assert
    assert result.returncode == 1
    assert "docker run --rm timed out" in result.stderr
    assert "could not be disabled" in result.stderr
    assert not (tmp_path / "probe-ok").exists()


def test_setup_cut_short_by_the_validators_deadline_says_so_on_stderr(tmp_path: Path) -> None:
    # Arrange: the probe is still running when the validator's `timeout` sends SIGTERM
    arguments = _setup_arguments(tmp_path, {"run_hang": True})
    process = subprocess.Popen(arguments, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    while not any(call[0] == "run" for call in json.loads((tmp_path / "state.json").read_text())["calls"]):
        assert process.poll() is None, process.communicate()
        time.sleep(0.05)

    # Act
    process.send_signal(signal.SIGTERM)
    _, stderr = process.communicate()

    # Assert
    assert process.returncode == 1
    assert "setup cut short by the validator's deadline during docker run --rm" in stderr
    assert not (tmp_path / "probe-ok").exists()



def test_an_unexpected_error_names_the_step_it_stopped_in_and_nothing_it_read(tmp_path: Path) -> None:
    # Arrange: the saved config cannot be read as a file (29 Nov a prod host said only "PermissionError"); a
    # directory fails for root too
    arguments = _setup_arguments(tmp_path, {"installed": True, "enabled": True})
    config = tmp_path / "plugins" / ("a" * 64) / "config.json"
    config.unlink()
    config.mkdir()

    # Act
    result = _run_on_a_virtual_clock(arguments)

    # Assert
    assert result.returncode == 1
    assert result.stderr.strip() == (
        "plugin verification failed during the read of the plugin's saved config: IsADirectoryError"
    )


def test_setup_cut_short_while_reading_the_plugins_saved_config_names_that_read(tmp_path: Path) -> None:
    # Arrange: plugin inspect answers, then the read of the plugin's saved config blocks (a named pipe) until the
    # validator's `timeout` sends SIGTERM; the reason must not name the inspect that already returned
    arguments = _setup_arguments(tmp_path, {"installed": True, "enabled": True})
    config = tmp_path / "plugins" / ("a" * 64) / "config.json"
    config.unlink()
    os.mkfifo(config)
    process = subprocess.Popen(arguments, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    writer = None
    while writer is None:  # a non-blocking writer opens only once the setup waits on the pipe as its reader
        assert process.poll() is None, process.communicate()
        try:
            writer = os.open(config, os.O_WRONLY | os.O_NONBLOCK)
        except OSError:
            time.sleep(0.01)

    # Act: the setup now waits in the read, with the writer held open and nothing written
    try:
        process.send_signal(signal.SIGTERM)
        _, stderr = process.communicate(timeout=20)
    finally:
        os.close(writer)

    # Assert
    assert process.returncode == 1
    assert any(call[1] == "inspect" for call in _plugin_calls(tmp_path))
    assert "setup cut short by the validator's deadline during the read of the plugin's saved config" in stderr

@pytest.mark.skipif(not Path("/proc/locks").exists(), reason="reads blocked lock waiters from /proc/locks")
def test_setup_cut_short_while_waiting_for_the_setup_lock_names_the_wait(tmp_path: Path) -> None:
    # Arrange: another setup holds the lock when the validator's `timeout` sends SIGTERM
    arguments = _setup_arguments(tmp_path, {}, alias="vloopback:v3")
    with open(tmp_path / "setup.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        process = subprocess.Popen(arguments, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        while not _blocked_on(tmp_path / "setup.lock"):  # the setup is waiting for the lock, not still starting
            assert process.poll() is None, "the setup ended before it waited for the lock"
            time.sleep(0.01)

        # Act
        process.send_signal(signal.SIGTERM)
        _, stderr = process.communicate(timeout=20)

    # Assert: the reason names the lock wait, and no docker command ran
    assert process.returncode == 1
    assert "setup cut short by the validator's deadline during the wait for the setup lock" in stderr
    assert json.loads((tmp_path / "state.json").read_text())["calls"] == []


def _blocked_on(lock_path: Path) -> bool:
    """True while some process waits for the flock on lock_path (Linux lists blocked waiters with `->`)."""
    if not lock_path.exists():
        return False
    inode = f":{lock_path.stat().st_ino} "
    return any("->" in line and inode in line for line in Path("/proc/locks").read_text().splitlines())


@pytest.mark.skipif(not Path("/proc/locks").exists(), reason="reads blocked lock waiters from /proc/locks")
@pytest.mark.asyncio
async def test_concurrent_setup_waits_for_the_first_install(tmp_path: Path) -> None:
    # Arrange: two rents reach the same absent plugin; the first install is held until the second setup is
    # seen waiting on the setup lock, so the overlap is certain and no wall-clock delay or bound decides it
    arguments = _setup_arguments(tmp_path, {"install_waits_for_release": True})
    processes = [
        await asyncio.create_subprocess_exec(
            *arguments, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        for _ in range(2)
    ]
    while not (
        any(call[:2] == ["plugin", "install"] for call in json.loads((tmp_path / "state.json").read_text())["calls"])
        and _blocked_on(tmp_path / "setup.lock")
    ):
        assert all(p.returncode is None for p in processes), "a setup ended before the overlap"
        await asyncio.sleep(0.01)

    # Act
    (tmp_path / "release").touch()
    outputs = await asyncio.gather(*(p.communicate() for p in processes))

    # Assert: both rents see the verified plugin; the second cannot race another install or enable.
    assert all(p.returncode == 0 for p in processes), outputs
    calls = _plugin_calls(tmp_path)
    assert sum(call[1] == "install" for call in calls) == 1
    assert sum(call[1] == "enable" for call in calls) == 1


@pytest.mark.parametrize("alias, generation", [("vloopback:v2", "v2"), ("vloopback:v3", "v3")])
@pytest.mark.asyncio
async def test_setup_command_quotes_the_root_and_never_installs_a_digest(alias, generation) -> None:
    # Arrange
    root = "/data/docker space'$(touch /tmp/unwanted)"
    tag, digest, _ = LOOPBACK_PLUGIN_BUILDS[alias]

    # Act
    args = shlex.split(loopback_plugin_setup_command(root, alias, 150))

    # Assert: the shell sees one literal path, with its generation's tag and digest passed separately.
    assert args[-4] == root
    assert args[-5] == "150"
    assert args[-3] == "/proc/1/root"
    assert args[-2] == f"/run/lock/lium-loopback-{generation}.lock"
    # the marker path is read by the backend's health check too (lium-platform#2126) and stays fixed
    assert args[-1] == ("" if generation == "v2" else f"/run/lock/lium-loopback-{generation}.probe-ok")
    assert args[2] == _SETUP_SCRIPT
    assert args[4:8] == [alias, tag, digest, generation]
    assert args[8] == ("" if generation == "v2" else "docker.io/library/alpine:3.19")
    assert "sha256" not in tag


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
