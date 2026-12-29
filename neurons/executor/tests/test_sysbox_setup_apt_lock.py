import os
import re
import subprocess

import pytest

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "nvidia_docker_sysbox_setup.sh")


@pytest.mark.parametrize(
    "error, busy_calls, code, calls",
    [("Could not get lock", 3, 0, 4), ("Could not get lock", 999, 1, 61), ("Unable to locate package x", 999, 1, 1)],
)
def test_apt_waits_for_a_held_lock_and_for_nothing_else(tmp_path, error, busy_calls, code, calls):
    count = tmp_path / "count"
    function = re.search(r"^apt_install\(\) \{\n.*?^\}\n", open(SCRIPT).read(), re.S | re.M).group(0)
    script = (
        "set -e\nsleep() { :; }\nfail() { echo \"$1\"; }\n"
        f"apt-get() {{ echo >> {count}; [ $(wc -l < {count}) -gt {busy_calls} ] || {{ echo 'E: {error}'; return 100; }}; }}\n"
        + function
        + "apt_install update -qq\n"
    )
    run = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert (run.returncode, len(count.read_text().splitlines())) == (code, calls), run.stdout + run.stderr
    assert (error in run.stdout) == (code == 1)
    assert run.stdout.count("Waiting up to 5 minutes") == (error == "Could not get lock")
