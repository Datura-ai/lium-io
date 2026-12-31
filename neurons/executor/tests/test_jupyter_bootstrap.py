import fcntl
import hashlib
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("manager, support, expected", [
    ("apt", "no-python", (0, True)), ("apt", "no-venv", (0, True)),
    ("apt", "working", (0, True)), ("apt", "install-fails", (42, False)),
    ("apk", "no-python", (0, True)),
])
def test_bootstrap_installs_only_missing_python_support(tmp_path: Path, manager: str, support: str, expected: tuple[int, bool]) -> None:
    # Arrange: package installation supplies Python and venv; failed installation starts without Python.
    commands: dict[str, str] = {
        "python": 'case "$1" in --version) exit 0;; -c) [ -f "$READY" ];; -m) echo venv >> "$LOG"; [ -f "$READY" ];; esac',
        "apt": "exit 0",
        "apt-get" if manager == "apt" else "apk": 'echo "packages $*" >> "$LOG"; [ "$FAIL" = 0 ] || exit 42\n'
                   'case "$1" in install|add) case " $* " in *" $REQUIRED "*) : > "$READY";; *) exit 43;; esac;'
                   'case "$0:$*" in */apk:*python3-pip*) exit 44;; esac; /bin/ln -sf "$BIN/python" "$BIN/python3";; esac',
    }
    for name, body in commands.items():
        path = tmp_path / name
        path.write_text("#!/bin/sh\nset -e\n" + body + "\n")
        path.chmod(0o755)
    if support in ("no-venv", "working"):
        (tmp_path / "python3").symlink_to(tmp_path / "python")
    if support == "working":
        (tmp_path / "ready").touch()
    functions = (Path(__file__).parents[1] / "run_jupyter.sh").read_text().split('# Parse command line arguments\nparse_arguments "$@"')[0]
    program = functions + '\ninstall_python_packages() { python3 -m venv "$BIN/env"; echo SETUP; }\ninstall_python_jupyter\n'
    # Act: run the real detection and system-package functions, stopping at the pip boundary.
    result = subprocess.run(["/bin/sh", "-c", program], capture_output=True, text=True, timeout=5,
                            env={"PATH": str(tmp_path), "BIN": str(tmp_path),
                                 "REQUIRED": "python3-venv" if manager == "apt" else "py3-pip", "READY": str(tmp_path / "ready"), "LOG": str(tmp_path / "calls"), "FAIL": "1" if support == "install-fails" else "0"})
    # Assert: healthy Python skips packages; failures stop before setup; success creates the venv.
    assert (result.returncode, "SETUP" in result.stdout) == expected, result.stdout + result.stderr
    calls = (tmp_path / "calls").read_text().splitlines()
    assert any(call.startswith("packages ") for call in calls) == (support != "working")
    assert (calls[-1] == "venv") == expected[1]


@pytest.mark.skipif(shutil.which("flock") is None, reason="needs util-linux flock")
@pytest.mark.parametrize("held", [False, True])
def test_the_apt_install_waits_for_the_pods_ssh_bootstrap_install(tmp_path: Path, held: bool) -> None:
    # Arrange: the SSH bootstrap's background apt install holds the shared lock
    for name, body in {"apt": "exit 0", "python3": "exit 0", "apt-get": 'echo "$1" >> "$LOG"'}.items():
        (tmp_path / name).write_text("#!/bin/sh\n" + body + "\n")
        (tmp_path / name).chmod(0o755)
    (tmp_path / "flock").symlink_to(shutil.which("flock"))
    functions = (Path(__file__).parents[1] / "run_jupyter.sh").read_text().split('# Parse command line arguments\nparse_arguments "$@"')[0]
    with open(tmp_path / "lium-apt.lock", "a") as lock:
        if held:
            fcntl.flock(lock, fcntl.LOCK_EX)
        # Act
        result = subprocess.run(["/bin/sh", "-c", functions + "\ninstall_system_packages\n"], capture_output=True, text=True, timeout=5,
                                env={"PATH": str(tmp_path), "LOG": str(tmp_path / "calls"), "LIUM_RUN_DIR": str(tmp_path), "LIUM_APT_LOCK_WAIT_SECS": "0"})
    # Assert: a held lock fails loudly with a word the validator raises on, and apt never runs under it
    assert (result.returncode != 0) is held, result.stdout + result.stderr
    assert ("Error:" in result.stderr) is held
    calls = (tmp_path / "calls").read_text().splitlines() if (tmp_path / "calls").exists() else []
    assert calls == ([] if held else ["update", "install"])


def test_the_jupyter_launch_is_kept_as_a_root_only_restart_script(tmp_path: Path) -> None:
    # Arrange: the validator rewrites root_dir as it copies the script; installs and the launch itself are stubbed.
    source = (Path(__file__).parents[1] / "run_jupyter.sh").read_text()
    source = source.replace("--ServerApp.root_dir=/root ", "--ServerApp.root_dir=/workspace ")
    restart = tmp_path / "restart.sh"
    program = source.replace("JUPYTER_RESTART_SCRIPT=/tmp/lium-jupyter-restart.sh", f"JUPYTER_RESTART_SCRIPT={restart}")
    program = program.replace('# Parse command line arguments\n', 'install_python_jupyter() { :; }\nsleep() { :; }\npgrep() { return 0; }\nsh() { echo "LAUNCH $1"; }\n')
    script = tmp_path / "run_jupyter.sh"  # a file, as in a pod: with `sh -c` the whole text is in this process's cmdline
    script.write_text(program)
    # Act
    token = "0123abcd"
    result = subprocess.run(["/bin/sh", str(script), "--pass" + f"word={token}", "--port=9001"],
                            capture_output=True, text=True, timeout=5)
    # Assert: launched through the kept script, which carries the same token, port and root and is readable by root only.
    assert f"LAUNCH {restart}" in result.stdout, result.stdout + result.stderr
    kept = restart.read_text()
    assert f"--IdentityProvider.token='{token}'" in kept and "--port=9001" in kept
    assert "--ServerApp.root_dir=/workspace" in kept
    path = hashlib.sha256(token.encode()).hexdigest()[:32]  # as docker_service._jupyter_url
    assert f"--ServerApp.base_url=/{path}/ " in kept
    assert "allow_origin" not in kept and "disable_check_xsrf" not in kept
    assert restart.stat().st_mode & 0o777 == 0o600
    assert subprocess.run(["/bin/sh", "-n", str(restart)]).returncode == 0


def test_the_previous_jupyter_on_the_port_is_stopped_before_the_new_one_starts(tmp_path: Path) -> None:
    # Arrange: Python runs a file whose path is Jupyter's, as in a pod; the path is swapped for one the test may write
    source = (Path(__file__).parents[1] / "run_jupyter.sh").read_text()
    functions = source.split('# Parse command line arguments\nparse_arguments "$@"')[0]
    functions = functions.replace("/opt/jupyter-env/bin", str(tmp_path)).replace("[j]upyter", "jupyter")
    program = (
        "import socket, sys, time\n"
        "s = socket.socket()\n"
        "if sys.argv[1] != 'none': s.bind(('127.0.0.1', int(sys.argv[1]))); s.listen()\n"
        "print(s.getsockname()[1] if sys.argv[1] != 'none' else 0, flush=True)\n"
        "time.sleep(60)\n"
    )
    jupyter, renter = tmp_path / "jupyter-lab", tmp_path / "watch.py"
    for file in (jupyter, renter):
        file.write_text(program)
    started: list[subprocess.Popen[str]] = []

    def start(file: Path, listen: str, *arguments: str) -> tuple[subprocess.Popen[str], int]:
        process = subprocess.Popen([sys.executable, str(file), listen, *arguments], stdout=subprocess.PIPE, text=True)
        started.append(process)
        assert process.stdout is not None
        return process, int(process.stdout.readline())

    try:
        listening, port = start(jupyter, "0")
        starting, _ = start(jupyter, "none", f"--port={port}")
        moved, _ = start(jupyter, "0", f"--port={port}")
        longer_port, _ = start(jupyter, "none", f"--port={port}0")
        names_the_path, _ = start(renter, "none", str(jupyter), f"--port={port}")
        # Act
        subprocess.run(["/bin/sh", "-c", functions + f"\nJUPYTER_PORT={port}\nstop_previous_jupyter\n"], check=True, timeout=40)
        # Assert: only the one on the port and the one about to take it are ended
        assert listening.wait(timeout=5) == -signal.SIGTERM
        assert starting.wait(timeout=5) == -signal.SIGTERM
        assert [process.poll() for process in (moved, longer_port, names_the_path)] == [None, None, None]
        assert source.index("\n    stop_previous_jupyter\n") < source.index('sh "$JUPYTER_RESTART_SCRIPT"')
    finally:
        for process in started:
            process.kill()
            process.wait()


@pytest.mark.parametrize("old, unreadable", [("10", "20"), ("20", "10")])
def test_a_process_whose_open_files_cannot_be_read_does_not_hide_the_previous_jupyter(tmp_path: Path, old: str, unreadable: str) -> None:
    # Arrange: a copy of /proc with the old Jupyter on 8888 and, before or after it, a Jupyter without a readable fd directory
    for pid in (old, unreadable):
        (tmp_path / "proc" / pid).mkdir(parents=True)
        (tmp_path / "proc" / pid / "cmdline").write_text("python3\0/opt/jupyter-env/bin/jupyter-lab\0--port=8888\0")
    (tmp_path / "proc" / old / "fd").mkdir()
    (tmp_path / "proc" / old / "fd" / "3").symlink_to("socket:[777]")
    (tmp_path / "proc" / "net").mkdir()
    (tmp_path / "proc" / "net" / "tcp").write_text("0: 00000000:22B8 00000000:0000 0A 0:0 0:0 0 0 0 777 1\n")
    functions = (Path(__file__).parents[1] / "run_jupyter.sh").read_text().split('# Parse command line arguments\nparse_arguments "$@"')[0]
    stubs = f'\nsleep() {{ :; }}\nkill() {{ echo "$*" >> killed; rm -r proc/{old}; }}\n'
    # Act
    subprocess.run(["/bin/sh", "-c", functions.replace("/proc/", "./proc/") + stubs + "stop_previous_jupyter\n"],
                   check=True, timeout=10, cwd=tmp_path)
    # Assert
    assert (tmp_path / "killed").read_text() == f"-s TERM {old}\n"


def test_another_users_previous_jupyter_is_stopped_though_its_open_files_cannot_be_read(tmp_path: Path) -> None:
    # Arrange: a copy of /proc without any fd directory; only user 1000 listens on 8888, and on 9000 too
    for pid, uid, port in (("10", 1000, 8888), ("20", 1001, 8888), ("30", 1000, 9000)):
        (tmp_path / "proc" / pid).mkdir(parents=True)
        (tmp_path / "proc" / pid / "cmdline").write_text(f"python3\0/opt/jupyter-env/bin/jupyter-lab\0--port={port}\0")
        (tmp_path / "proc" / pid / "status").write_text(f"Name:\tjupyter-lab\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\n")
    (tmp_path / "proc" / "net").mkdir()
    row = "   0: 00000000:{} 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 777 1 0 100 0 0 10 0\n"
    (tmp_path / "proc" / "net" / "tcp").write_text(row.format("22B8") + row.format("2328"))
    functions = (Path(__file__).parents[1] / "run_jupyter.sh").read_text().split('# Parse command line arguments\nparse_arguments "$@"')[0]
    stubs = '\nsleep() { :; }\nkill() { echo "$*" >> killed; rm -r proc/10; }\n'
    # Act
    subprocess.run(["/bin/sh", "-c", functions.replace("/proc/", "./proc/") + stubs + "stop_previous_jupyter\n"],
                   check=True, timeout=10, cwd=tmp_path)
    # Assert: not the other user's, not the one on another port
    assert (tmp_path / "killed").read_text() == "-s TERM 10\n"
