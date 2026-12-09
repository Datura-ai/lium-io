"""The measured CVM boot keeps rental containers off the VM host's services.

The host's own services answer at the guest's default gateway; only the VM's own system talks to them, never a
container. dstack runs app/init_script.sh in dstack-prepare.service, which is ordered before docker.service, so
init_script must put a DOCKER-USER drop for new connections to that address in place and turn IPv6 forwarding off
before dockerd can start any container. app/pre_launch_script.sh runs after dockerd and restarts it: afterwards the
drop must still be there, no docker network may have IPv6, and forwarding must be off again. Either script stops
the boot when it cannot. Runs the real scripts with stub tools on PATH; addresses are documentation-range ones.
"""

import os
import subprocess
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[3] / "neurons" / "executor" / "dstacktee" / "app"
INIT = APP / "init_script.sh"
PRE_LAUNCH = APP / "pre_launch_script.sh"
GATEWAY = "192.0.2.1"
ROUTE = f"default via {GATEWAY} dev eth0 proto dhcp src 192.0.2.15 metric 100"
DROP = f"-d {GATEWAY}/32 -m conntrack --ctstate NEW -j DROP"
SET_V6_OFF = "sysctl -w net.ipv6.conf.all.forwarding=0"
RESTART = "systemctl restart docker"


def _stub(bin_dir: Path, name: str, body: str) -> None:
    path = bin_dir / name
    # printf, not echo: sh's echo stops at the "\c" in the sysbox installer's command
    path.write_text(f'#!/bin/sh\nprintf "%s\\n" "{name} $*" >> "$CALLS"\n{body}\n')
    path.chmod(0o755)


def _run(
    tmp_path: Path,
    script: Path,
    iptables_fails: bool = False,
    route: str = ROUTE,
    v6_forwarding: str | None = "1",
    v6_write_sticks: bool = True,
    docker_v6: str = "false",
) -> tuple[subprocess.CompletedProcess, list[str], Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls"
    calls.touch()
    v6 = tmp_path / "v6_forwarding"
    if v6_forwarding is not None:
        v6.write_text(v6_forwarding)
    # dockerd turns IPv6 forwarding back on as it starts
    _stub(
        bin_dir,
        "systemctl",
        f'[ "$*" = "restart docker" ] && [ -f "{v6}" ] && printf 1 > "{v6}"\nexit 0',
    )
    _stub(bin_dir, "chmod", "exit 0")
    _stub(bin_dir, "dstack-util", "exit 0")
    _stub(
        bin_dir,
        "docker",
        f'case "$1" in info) echo \'{{"sysbox-runc":{{}}}}\';; network) echo "bridge {docker_v6}";; esac',
    )
    _stub(bin_dir, "ip", f'[ "$*" = "-4 route show default" ] && echo "{route}"\nexit 0')
    # a guest without an IPv6 stack has no forwarding key: `sysctl -n` fails
    write = f'printf 0 > "{v6}"' if v6_write_sticks else ":"
    _stub(
        bin_dir,
        "sysctl",
        f'[ -f "{v6}" ] || exit 1\ncase "$1" in -n) cat "{v6}";; -w) {write};; esac',
    )
    # -I adds the drop and -C finds it; a failing iptables does neither
    _stub(bin_dir, "iptables", f'[ "$1" = "-N" ] && exit 0\nexit {1 if iptables_fails else 0}')
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "CALLS": str(calls)}
    result = subprocess.run(
        ["bash", str(script)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30
    )
    return result, calls.read_text().splitlines(), v6


def test_init_puts_the_drop_in_place_before_docker_starts(tmp_path):
    result, calls, v6 = _run(tmp_path, INIT)
    assert result.returncode == 0, result.stderr
    assert f"iptables -I DOCKER-USER {DROP}" in calls
    assert v6.read_text() == "0"


def test_pre_launch_checks_the_drop_and_ipv6_after_the_docker_restart(tmp_path):
    result, calls, v6 = _run(tmp_path, PRE_LAUNCH)
    assert result.returncode == 0, result.stderr
    after = calls[calls.index(RESTART) :]
    assert f"iptables -C DOCKER-USER {DROP}" in after
    assert SET_V6_OFF in after
    assert v6.read_text() == "0"


FAULTS = [{"iptables_fails": True}, {"route": ""}, {"v6_write_sticks": False}]


@pytest.mark.parametrize(
    "script, fault",
    [(INIT, f) for f in FAULTS] + [(PRE_LAUNCH, f) for f in [*FAULTS, {"docker_v6": "true"}]],
)
def test_boot_stops_when_the_host_cannot_be_kept_off(tmp_path, script, fault):
    result, _, _ = _run(tmp_path, script, **fault)
    assert result.returncode != 0


@pytest.mark.parametrize("script", [INIT, PRE_LAUNCH])
def test_boot_without_an_ipv6_stack_goes_on(tmp_path, script):
    result, calls, _ = _run(tmp_path, script, v6_forwarding=None)
    assert result.returncode == 0, result.stderr
    assert not [c for c in calls if c.startswith("sysctl -w")]
