import os
import re
import subprocess

import pytest

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "nvidia_docker_sysbox_setup.sh")


@pytest.mark.parametrize(
    "error, busy_calls, code, calls",
    [("Could not get lock", 3, 0, 4), ("Could not get lock", 999, 1, 51), ("Unable to locate package x", 999, 1, 1)],
)
def test_apt_waits_for_a_held_lock_and_for_nothing_else(tmp_path, error, busy_calls, code, calls):
    run, count = _run(tmp_path, error, busy_calls, "APT_LOCK_WAIT=300\napt_install update -qq\n")
    assert (run.returncode, len(count.read_text().splitlines())) == (code, calls), run.stdout + run.stderr
    assert (error in run.stdout) == (code == 1)
    assert run.stdout.count("Waiting up to 5 minutes") == (error == "Could not get lock")


def test_a_lock_held_all_along_ends_the_install_and_its_no_upgrade_try_after_five_minutes_together(tmp_path):
    step = re.search(r"^APT_LOCK_WAIT=300[^\n]*\nif ! apt_install install .*?^fi\n", open(SCRIPT).read(), re.S | re.M)
    run, count = _run(tmp_path, "Could not get lock", 999, "trap 'echo ended at $SECONDS' EXIT\n" + step.group(0))
    assert (run.returncode, len(count.read_text().splitlines())) == (1, 52), run.stdout + run.stderr
    assert "ended at 302\n" in run.stdout  # 300 s of waiting and the last call of each try


def test_a_non_lock_failure_uses_time_before_the_no_upgrade_try(tmp_path):
    count = tmp_path / "count"
    function = re.search(r"^apt_install\(\) \{\n.*?^\}\n", open(SCRIPT).read(), re.S | re.M).group(0)
    script = (
        "set -e\nunset SECONDS; SECONDS=0\n"
        f"sleep() {{ SECONDS=$((SECONDS + $1)); }}\nfail() {{ echo \"$1\"; }}\n"
        f"apt-get() {{ n=$(wc -l < {count} 2>/dev/null || echo 0); "
        "[ $n -gt 0 ] && SECONDS=$((SECONDS + 1)) || SECONDS=$((SECONDS + 4)); echo >> "
        f"{count}; [ $n -gt 0 ] && echo 'E: Could not get lock' || echo 'E: package failed'; return 100; }}\n"
        + function
        + "APT_LOCK_WAIT=10\nif ! apt_install install x; then apt_install install --no-upgrade x || true; fi\n"
        + f"echo remaining=$APT_LOCK_WAIT calls=$(wc -l < {count})\n"
    )
    run = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert "remaining=-1 calls=3" in run.stdout, run.stdout + run.stderr


def _run(tmp_path, error, busy_calls, call):
    count = tmp_path / "count"
    function = re.search(r"^apt_install\(\) \{\n.*?^\}\n", open(SCRIPT).read(), re.S | re.M).group(0)
    script = (
        # a clock of its own: each apt call takes a second
        "set -e\nunset SECONDS; SECONDS=0\nsleep() { SECONDS=$((SECONDS + $1)); }\nfail() { echo \"$1\"; }\n"
        f"apt-get() {{ SECONDS=$((SECONDS + 1)); echo >> {count}; [ $(wc -l < {count}) -gt {busy_calls} ] || {{ echo 'E: {error}'; return 100; }}; }}\n"
        + function
        + call
    )
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True), count
