"""DAH-7354: lium-sysbox-runc shifts back a writable layer a failed Sysbox start left in a pod's uid range, then runs
sysbox-runc; the reset's --bundle mode decides whether a layer is stale."""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "nvidia_docker_sysbox_setup.sh"))
WRAPPER = "/usr/local/sbin/lium-sysbox-runc"
RESET = "/usr/local/sbin/lium-sysbox-layer-reset"
UPPER = "/var/lib/docker/overlay2/m1/diff"
MERGED = "/var/lib/docker/overlay2/m1/merged"
BUNDLE = "/run/containerd/io.containerd.runtime.v2.task/moby/c1"


def _function(name: str) -> str:
    match = re.search(rf"^{name}\(\) \{{\n.*?^\}}\n", open(SCRIPT).read(), re.S | re.M)
    assert match, name
    return match.group(0)


def _version(name: str) -> int:
    return int(re.search(rf"^{name}=(\d+)$", open(SCRIPT).read(), re.M).group(1))


def _bash(root, call: str) -> subprocess.CompletedProcess:
    script = (
        'host_path() { echo "${SYSBOX_SETUP_HOST_ROOT:-}$1"; }\nwarn() { echo "WARN $*"; }\n'
        + f"LAYER_RESET_VERSION={_version('LAYER_RESET_VERSION')}\n"
        + f"SYSBOX_RUNTIME_WRAPPER_VERSION={_version('SYSBOX_RUNTIME_WRAPPER_VERSION')}\n"
        + "".join(
            _function(n)
            for n in (
                "docker_containerd_address", "systemd_quote", "systemd_env", "layer_reset_step", "layer_reset_program",
                "shift_sysbox_layers_back_at_boot", "sysbox_runtime_path", "docker_reload_runtime",
                "install_sysbox_runtime_wrapper", "remove_sysbox_runtime_wrapper", "remove_layer_reset",
            )
        )
        + call
    )
    return subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, env={**os.environ, "SYSBOX_SETUP_HOST_ROOT": str(root)}
    )


def _daemon_json(root, runtimes=None) -> Path:
    cfg = root / "etc/docker/daemon.json"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    d = {"log-driver": "json-file", "data-root": "/var/lib/docker"}
    d["runtimes"] = runtimes if runtimes is not None else {"sysbox-runc": {"path": "/usr/bin/sysbox-runc"}, "nvidia": {}}
    cfg.write_text(json.dumps(d))
    return cfg


def _installed(root) -> Path:
    _daemon_json(root)
    out = _bash(root, "install_sysbox_runtime_wrapper\n")
    assert out.returncode == 0, out.stderr
    return root


def _host(root, *, slice_base: int, owner: int, upperdir: str = UPPER, mounted: bool = True) -> None:
    """A sysbox range starting at slice_base, one container whose writable layer top is owned by owner (uid and gid),
    its bundle, and the mount table the shim sees."""
    (root / "etc").mkdir(parents=True, exist_ok=True)
    (root / "etc/subuid").write_text(f"ubuntu:100000:65536\nsysbox:{slice_base}:65536\n")
    (root / "etc/subgid").write_text(f"ubuntu:100000:65536\nsysbox:{slice_base}:65536\n")
    upper = root / UPPER.lstrip("/")
    (upper / "etc").mkdir(parents=True, exist_ok=True)
    (upper / "etc/sudoers").write_text("root ALL=(ALL) ALL\n")
    (root / MERGED.lstrip("/")).mkdir(parents=True, exist_ok=True)
    if os.getuid() == 0:
        for p in (upper, upper / "etc", upper / "etc/sudoers"):
            os.lchown(p, owner, owner)
    bundle = root / BUNDLE.lstrip("/")
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "config.json").write_text(json.dumps({"root": {"path": MERGED}}))
    (root / "proc/self").mkdir(parents=True, exist_ok=True)
    line = f"36 25 0:32 / {MERGED} rw,relatime shared:1 - overlay overlay rw,lowerdir=/x/l/A,upperdir={upperdir},workdir=/x/w\n"
    (root / "proc/self/mountinfo").write_text("22 1 8:1 / / rw - ext4 /dev/sda1 rw\n" + (line if mounted else ""))


def _reset(root, *args) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", str(root / RESET.lstrip("/")), *args],
        env={**os.environ, "LIUM_LAYER_RESET_ROOT": str(root)}, capture_output=True, text=True,
    )


def _me() -> int:
    # the pod's slice base: the test user's own uid when not root (only it can own a file); as root a real slice, since
    # a base of 0 maps every uid back onto itself and nothing is shifted
    return os.getuid() or 165536


# --- the reset's --bundle mode: is this container's layer stale? ---------------------------------------------------


def test_a_layer_in_one_slice_of_sysboxs_range_is_shifted_back(tmp_path):
    _installed(tmp_path)
    _host(tmp_path, slice_base=_me(), owner=_me())
    out = _reset(tmp_path, "--bundle", BUNDLE, "--dry-run")
    assert out.returncode == 10, out.stdout + out.stderr
    assert re.fullmatch(rf"would shift 3 entries of \.\.\..*{re.escape(UPPER)} back from {_me()}\n", out.stdout)


def test_a_correctly_mapped_layer_is_left_alone(tmp_path):
    # Sysbox's own revert left the top outside its range (0:0 on a host): nothing stale, nothing printed or touched
    _installed(tmp_path)
    _host(tmp_path, slice_base=_me() + 1_000_000, owner=_me())
    before = {p: os.lstat(p) for p in (tmp_path / UPPER.lstrip("/")).rglob("*")}
    out = _reset(tmp_path, "--bundle", BUNDLE)
    assert (out.returncode, out.stdout) == (0, ""), out.stderr
    assert {p: (s.st_uid, s.st_gid, s.st_mode) for p, s in before.items()} == {
        p: (os.lstat(p).st_uid, os.lstat(p).st_gid, os.lstat(p).st_mode) for p in before
    }


def _bundle_journal(root, entries) -> Path:
    j = root / "var/lib/lium-sysbox-layer-reset" / (
        "pending-" + hashlib.sha256(UPPER.encode()).hexdigest()[:16] + ".jsonl")
    j.parent.mkdir(parents=True, exist_ok=True)
    j.write_text("".join(json.dumps(e) + "\n" for e in entries))
    return j


def test_a_create_cut_off_after_its_last_chown_is_restored_before_the_layer_reads_clean(tmp_path):
    # the top is back outside the range, but a setuid file's mode was still stripped when the shift stopped
    _installed(tmp_path)
    _host(tmp_path, slice_base=_me() + 1_000_000, owner=_me())
    target = tmp_path / UPPER.lstrip("/") / "etc/sudoers"
    target.chmod(0o644)
    j = _bundle_journal(tmp_path, [{"p": os.path.realpath(target), "m": 0o4755, "c": None}])
    out = _reset(tmp_path, "--bundle", BUNDLE)
    assert out.returncode == 0, out.stdout + out.stderr
    assert target.stat().st_mode & 0o7777 == 0o4755 and not j.exists()


def test_a_journal_that_cannot_be_replayed_refuses_the_create_and_is_kept(tmp_path):
    _installed(tmp_path)
    _host(tmp_path, slice_base=_me() + 1_000_000, owner=_me())
    target = tmp_path / UPPER.lstrip("/") / "etc/sudoers"
    j = _bundle_journal(tmp_path, [{"p": os.path.realpath(target), "m": "not a mode", "c": None}])
    out = _reset(tmp_path, "--bundle", BUNDLE)
    assert out.returncode == 1 and out.stdout.startswith("failed: "), out.stdout + out.stderr
    assert j.exists()  # the next create, or the next boot, tries again


def test_the_boot_reset_replays_a_create_s_journal_before_it_walks_any_layer(tmp_path):
    _installed(tmp_path)
    (tmp_path / "etc").mkdir(exist_ok=True)
    (tmp_path / "etc/subuid").write_text(f"sysbox:{_me()}:65536\n")
    (tmp_path / "etc/subgid").write_text(f"sysbox:{os.getgid()}:65536\n")
    target = tmp_path / "usr-bin-sudo"
    target.write_text("")
    target.chmod(0o755)
    j = _bundle_journal(tmp_path, [{"p": os.path.realpath(target), "m": 0o4755, "c": None}])
    out = subprocess.run(
        [sys.executable, "-I", str(tmp_path / RESET.lstrip("/"))],
        env={**os.environ, "LIUM_LAYER_RESET_ROOT": str(tmp_path), "LIUM_DOCKER_DATA_ROOT": "/var/lib/docker"},
        capture_output=True, text=True,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert target.stat().st_mode & 0o7777 == 0o4755 and not j.exists()


def test_a_relative_upperdir_is_found_in_dockers_overlay2_home(tmp_path):
    _installed(tmp_path)
    _host(tmp_path, slice_base=_me(), owner=_me(), upperdir="m1/diff")
    out = _reset(tmp_path, "--bundle", BUNDLE, "--dry-run")
    assert out.returncode == 10, out.stdout + out.stderr


@pytest.mark.parametrize(
    "case, why",
    [
        ("not_mounted", "no overlay mounted at"),
        ("relative_nowhere", "relative upperdir"),
        ("no_config", "FileNotFoundError"),
    ],
)
def test_a_layer_that_cannot_be_read_is_unresolved_and_untouched(tmp_path, case, why):
    _installed(tmp_path)
    _host(tmp_path, slice_base=_me(), owner=_me(), mounted=case != "not_mounted",
          upperdir="nowhere/diff" if case == "relative_nowhere" else UPPER)
    if case == "no_config":
        (tmp_path / BUNDLE.lstrip("/") / "config.json").unlink()
    out = _reset(tmp_path, "--bundle", BUNDLE)
    assert out.returncode == 20 and out.stdout.startswith("unresolved: ") and why in out.stdout, out.stdout + out.stderr


@pytest.mark.skipif(os.getuid() == 0, reason="needs a gid outside the uid's slice, which only root can set")
def test_a_top_whose_uid_and_gid_are_not_one_slice_is_not_shifted(tmp_path):
    # uid in sysbox's uid range, gid outside its gid range: not provably this pod's own chown
    _installed(tmp_path)
    _host(tmp_path, slice_base=_me(), owner=_me())
    (tmp_path / "etc/subgid").write_text(f"sysbox:{os.getgid() + 1_000_000}:65536\n")
    out = _reset(tmp_path, "--bundle", BUNDLE)
    assert out.returncode == 20 and "not one slice" in out.stdout, out.stdout + out.stderr


@pytest.mark.skipif(os.getuid() == 0, reason="root reads a mode 000 directory")
def test_a_stale_layer_that_cannot_be_shifted_back_fails(tmp_path):
    _installed(tmp_path)
    _host(tmp_path, slice_base=_me(), owner=_me())
    blocked = tmp_path / UPPER.lstrip("/") / "etc"
    blocked.chmod(0)
    try:
        out = _reset(tmp_path, "--bundle", BUNDLE)
    finally:
        blocked.chmod(0o755)
    assert out.returncode == 1 and out.stdout.startswith("failed: PermissionError"), out.stdout + out.stderr


def test_the_boot_path_still_ignores_the_bundle_mode(tmp_path):
    # no --bundle: the boot reset runs as before (here: no containers, nothing to do)
    _installed(tmp_path)
    (tmp_path / "etc").mkdir(exist_ok=True)
    (tmp_path / "etc/subuid").write_text(f"sysbox:{_me()}:65536\n")
    (tmp_path / "etc/subgid").write_text(f"sysbox:{os.getgid()}:65536\n")
    out = subprocess.run(
        [sys.executable, "-I", str(tmp_path / RESET.lstrip("/"))],
        env={**os.environ, "LIUM_LAYER_RESET_ROOT": str(tmp_path), "LIUM_DOCKER_DATA_ROOT": "/var/lib/docker"},
        capture_output=True, text=True,
    )
    assert (out.returncode, out.stdout) == (0, ""), out.stderr


# --- the wrapper: what it runs, refuses and logs ---------------------------------------------------------------------


def _wrapper_host(tmp_path, reset_exit: int | None):
    """The installed wrapper with a stand-in sysbox-runc (records its argv) and a stand-in reset exiting reset_exit
    (records its argv; None = no reset program)."""
    _installed(tmp_path)
    real = tmp_path / "usr/bin/sysbox-runc"
    real.parent.mkdir(parents=True, exist_ok=True)
    real.write_text(f"#!/bin/sh\necho \"$0 $*\" > {tmp_path}/real.argv\n")
    real.chmod(0o755)
    reset = tmp_path / RESET.lstrip("/")
    if reset_exit is None:
        reset.unlink()
    else:
        reset.write_text(
            f"import sys\nopen({str(tmp_path / 'reset.argv')!r}, 'w').write(' '.join(sys.argv[1:]))\n"
            f"print('reset said {reset_exit}')\nsys.exit({reset_exit})\n"
        )


def _wrap(tmp_path, *args):
    return subprocess.run(
        [sys.executable, "-I", str(tmp_path / WRAPPER.lstrip("/")), *args],
        env={**os.environ, "LIUM_LAYER_RESET_ROOT": str(tmp_path)}, capture_output=True, text=True,
    )


def _log(tmp_path):
    f = tmp_path / "var/log/lium/sysbox-runc.jsonl"
    return [json.loads(line) for line in f.read_text().splitlines()] if f.exists() else []


CREATE = ["--root", "/run/sysbox", "--log", "/l.json", "--log-format", "json", "--systemd-cgroup",
          "create", "--bundle", BUNDLE, "--pid-file", "/p.pid", "c1"]


@pytest.mark.parametrize("reset_exit, event", [(0, None), (10, "shifted_back"), (20, "unresolved"), (2, "unresolved")])
def test_the_wrapper_runs_sysbox_runc_with_the_same_arguments_unless_refused(tmp_path, reset_exit, event):
    _wrapper_host(tmp_path, reset_exit)
    out = _wrap(tmp_path, *CREATE)
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "reset.argv").read_text() == f"--bundle {BUNDLE}"
    assert (tmp_path / "real.argv").read_text() == f"/usr/bin/sysbox-runc {' '.join(CREATE)}\n".replace(
        "/usr/bin", str(tmp_path) + "/usr/bin", 1
    )
    assert [e["event"] for e in _log(tmp_path)] == ([event] if event else [])
    if event:
        assert _log(tmp_path)[0]["container"] == "c1" and "reset said" in _log(tmp_path)[0]["detail"]


def test_a_stale_layer_not_shifted_back_refuses_only_that_create(tmp_path):
    _wrapper_host(tmp_path, 1)
    out = _wrap(tmp_path, *CREATE)
    assert out.returncode == 1
    assert "refused to create c1" in out.stderr
    assert not (tmp_path / "real.argv").exists()
    assert [e["event"] for e in _log(tmp_path)] == ["create_refused"]


def test_a_missing_reset_program_never_blocks_a_create(tmp_path):
    _wrapper_host(tmp_path, None)
    out = _wrap(tmp_path, *CREATE)
    assert out.returncode == 0 and (tmp_path / "real.argv").exists(), out.stderr
    assert [(e["event"], e["detail"]) for e in _log(tmp_path)] == [("unresolved", "reset program missing")]


@pytest.mark.parametrize("args", [["--root", "/run/sysbox", "start", "c1"], ["exec", "c1"], ["delete", "-f", "c1"],
                                  ["--version"], ["state", "c1"]])
def test_other_commands_go_straight_to_sysbox_runc(tmp_path, args):
    _wrapper_host(tmp_path, 1)
    out = _wrap(tmp_path, *args)
    assert out.returncode == 0, out.stderr
    assert not (tmp_path / "reset.argv").exists() and (tmp_path / "real.argv").exists()
    assert _log(tmp_path) == []


def test_run_is_healed_like_create_and_the_bundle_defaults_to_the_current_directory(tmp_path):
    _wrapper_host(tmp_path, 0)
    out = subprocess.run(
        [sys.executable, "-I", str(tmp_path / WRAPPER.lstrip("/")), "run", "c1"],
        env={**os.environ, "LIUM_LAYER_RESET_ROOT": str(tmp_path)}, capture_output=True, text=True, cwd=tmp_path,
    )
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "reset.argv").read_text() == f"--bundle {tmp_path}"


# --- install and remove -----------------------------------------------------------------------------------------------


def test_the_install_points_dockers_runtime_at_the_wrapper_and_keeps_the_rest(tmp_path):
    _installed(tmp_path)
    d = json.loads((tmp_path / "etc/docker/daemon.json").read_text())
    assert d["runtimes"] == {"sysbox-runc": {"path": WRAPPER}, "nvidia": {}}
    assert d["log-driver"] == "json-file"
    assert (tmp_path / "etc/lium/sysbox-runc.real").read_text() == "/usr/bin/sysbox-runc\n"
    wrapper = (tmp_path / WRAPPER.lstrip("/")).read_text().splitlines()
    assert wrapper[1] == f"# lium-sysbox-runc-version={_version('SYSBOX_RUNTIME_WRAPPER_VERSION')}"
    assert os.access(tmp_path / WRAPPER.lstrip("/"), os.X_OK)
    # the reset program the wrapper runs comes with it, at the current version
    assert (tmp_path / "etc/systemd/system/lium-sysbox-layer-reset.service").read_text().startswith(
        f"# lium-layer-reset-version={_version('LAYER_RESET_VERSION')}\n"
    )


def test_a_second_install_keeps_the_real_runtime_not_the_wrapper(tmp_path):
    _installed(tmp_path)
    assert _bash(tmp_path, "install_sysbox_runtime_wrapper\n").returncode == 0
    assert (tmp_path / "etc/lium/sysbox-runc.real").read_text() == "/usr/bin/sysbox-runc\n"


def test_old_containers_at_the_fixed_path_do_not_stop_the_wrapper_install(tmp_path):
    cfg = _daemon_json(tmp_path)
    cfg.write_text(json.dumps({**json.loads(cfg.read_text()), "data-root": "/data/docker"}))
    (tmp_path / "var/lib/docker/containers/aaaa").mkdir(parents=True)

    out = _bash(tmp_path, "install_sysbox_runtime_wrapper\n")

    assert out.returncode == 0, out.stderr
    assert json.loads(cfg.read_text())["runtimes"]["sysbox-runc"]["path"] == WRAPPER
    assert (tmp_path / "usr/local/sbin/lium-sysbox-layer-reset").exists()  # the program the wrapper runs


def test_an_install_without_a_sysbox_runtime_entry_fails_and_writes_no_runtime(tmp_path):
    _daemon_json(tmp_path, runtimes={"nvidia": {}})
    out = _bash(tmp_path, 'install_sysbox_runtime_wrapper; echo "rc=$? step=$LAYER_RESET_FAILED_STEP"\n')
    assert out.stdout.strip().splitlines()[-1] == "rc=1 step=daemon-json"
    assert "no sysbox-runc runtime path" in out.stderr
    assert json.loads((tmp_path / "etc/docker/daemon.json").read_text())["runtimes"] == {"nvidia": {}}


def test_remove_puts_the_runtime_back_and_keeps_the_wrapper_for_running_containers(tmp_path):
    _installed(tmp_path)
    out = _bash(tmp_path, "remove_sysbox_runtime_wrapper\n")
    assert out.returncode == 0, out.stderr
    d = json.loads((tmp_path / "etc/docker/daemon.json").read_text())
    assert d["runtimes"]["sysbox-runc"] == {"path": "/usr/bin/sysbox-runc"}
    # the shims of containers created through it keep calling it, so it stays (it passes their calls through)
    assert (tmp_path / WRAPPER.lstrip("/")).exists() and (tmp_path / "etc/lium/sysbox-runc.real").exists()
    assert (tmp_path / RESET.lstrip("/")).exists()


def test_a_remove_whose_reload_fails_leaves_docker_on_the_wrapper_and_a_retry_does_the_same(tmp_path):
    _installed(tmp_path)
    call = "docker_reload_runtime() { return 1; }\nremove_sysbox_runtime_wrapper\n"
    for _ in range(2):
        assert _bash(tmp_path, call).returncode != 0
        d = json.loads((tmp_path / "etc/docker/daemon.json").read_text())
        assert d["runtimes"]["sysbox-runc"] == {"path": WRAPPER}
        assert (tmp_path / WRAPPER.lstrip("/")).exists()
    assert (tmp_path / "etc/lium/sysbox-runc.real").read_text() == "/usr/bin/sysbox-runc\n"


def test_removing_the_layer_reset_keeps_the_program_the_installed_wrapper_runs(tmp_path):
    _installed(tmp_path)
    program = (tmp_path / RESET.lstrip("/")).read_bytes()
    out = _bash(tmp_path, "remove_layer_reset\n")
    assert out.returncode == 0, out.stderr
    assert not (tmp_path / "etc/systemd/system/lium-sysbox-layer-reset.service").exists()
    assert (tmp_path / RESET.lstrip("/")).read_bytes() == program


def test_removing_the_layer_reset_without_the_wrapper_removes_the_program(tmp_path):
    _installed(tmp_path)
    (tmp_path / WRAPPER.lstrip("/")).unlink()
    assert _bash(tmp_path, "remove_layer_reset\n").returncode == 0
    assert not (tmp_path / RESET.lstrip("/")).exists()


@pytest.mark.parametrize("reads_before_applied, ok", [(0, True), (3, True), (100, False)])
def test_the_reload_waits_for_docker_to_report_the_new_runtime(tmp_path, reads_before_applied, ok):
    # `systemctl reload docker` only sends dockerd a SIGHUP: `docker info` shows the old path until dockerd applies it
    reads = tmp_path / "reads"
    stubs = (
        "systemctl() { return 0; }\nsleep() { :; }\n"
        f"docker() {{ n=$(($(cat {reads} 2>/dev/null || echo 0) + 1)); echo $n > {reads}; "
        f"[ $n -gt {reads_before_applied} ] && p=/new || p=/old; "
        "echo '{\"sysbox-runc\": {\"path\": \"'$p'\"}}'; }\n"
    )
    stubs += "version_ge() { return 0; }\ndocker_server_version() { echo 29.3.0; }\n"
    script = stubs + _function("docker_reload_runtime") + "docker_reload_runtime /new\n"
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                         env={k: v for k, v in os.environ.items() if k != "SYSBOX_SETUP_HOST_ROOT"})
    assert (out.returncode == 0) == ok, out.stderr


@pytest.mark.parametrize(
    "version, reloads",
    [("28.5.2", True), ("29.0.0", False), ("29.1.3", False), ("29.2.1", False), ("29.3.0", True), ("", False)],
)
def test_a_docker_that_loses_its_dns_on_a_reload_is_not_reloaded(tmp_path, version, reloads):
    called = tmp_path / "called"
    script = (
        f"systemctl() {{ [ $1 = reload ] && touch {called}; return 0; }}\n"
        f"docker() {{ if [ $1 = version ]; then echo {version}; "
        "else echo '{\"sysbox-runc\": {\"path\": \"/new\"}}'; fi; }\n"
        + "".join(_function(n) for n in ("version_ge", "docker_server_version"))
        + _function("docker_reload_runtime")
        + "docker_reload_runtime /new\n"
    )
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                         env={k: v for k, v in os.environ.items() if k != "SYSBOX_SETUP_HOST_ROOT"})
    assert (out.returncode == 0) == bool(version), out.stderr  # no version = failure, the caller undoes it
    assert called.exists() == reloads


def test_a_reload_requires_two_matching_docker_versions_before_changing_the_runtime(tmp_path):
    called = tmp_path / "called"
    script = (
        f"systemctl() {{ [ $1 = reload ] && touch {called}; return 0; }}\n"
        "docker() { if [ $1 = version ]; then [ -e " + str(called) + ".read ] || echo 29.3.1; "
        "touch " + str(called) + ".read; else echo '{\"sysbox-runc\": {\"path\": \"/new\"}}'; fi; }\n"
        + "".join(_function(n) for n in ("version_ge", "docker_server_version"))
        + _function("docker_reload_runtime")
        + "docker_reload_runtime /new\n"
    )
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                         env={k: v for k, v in os.environ.items() if k != "SYSBOX_SETUP_HOST_ROOT"})
    assert out.returncode == 1 and not called.exists(), out.stdout + out.stderr


def test_install_runtime_wrapper_mode_answers_one_line_without_root():
    if os.getuid() == 0:
        pytest.skip("runs as root")
    for option, answer in (("--install-runtime-wrapper", "runtime_wrapper_skipped not_root"),
                           ("--remove-runtime-wrapper", "runtime_wrapper_skipped not_root")):
        out = subprocess.run(["bash", SCRIPT, option], capture_output=True, text=True)
        assert (out.returncode, out.stdout) == (0, answer + "\n"), out.stderr
