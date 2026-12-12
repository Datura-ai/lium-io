"""The measured CVM boot keeps rental containers off the VM host's services.

The host's own services answer at the guest's default gateway; only the VM's own system talks to them, never a
container. dstack runs app/init_script.sh in dstack-prepare.service, which is ordered before docker.service, so
init_script must put a DOCKER-USER drop for new connections to that address in place and turn IPv6 forwarding off
before dockerd can start any container. app/pre_launch_script.sh runs after dockerd and restarts it: afterwards the
drop must still be there, no docker network may have IPv6, and forwarding must be off again. Either script stops
the boot when it cannot. Runs the real scripts with stub tools on PATH; addresses are documentation-range ones.
"""

import importlib.util
import json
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
        'case "$1" in info) echo \'{"sysbox-runc":{}}\';; '
        f'network) printf "bridge false\\nrental-net {docker_v6}\\n";; esac',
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
    cmd = ["bash", str(script)] if isinstance(script, Path) else ["bash", "-c", script]
    result = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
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


# A VM boot as dstack runs it: dstack-prepare.service (init_script) is ordered before docker.service, and dockerd
# brings back an unless-stopped rental of the previous boot as it starts, before app-compose.service runs
# pre_launch_script. The rental notes what is already in place when it starts.
BOOT = f"""
: > rental
bash "{INIT}" || exit 10
grep -qxF "iptables -I DOCKER-USER {DROP}" "$CALLS" && echo drop >> rental
[ "$(cat v6_forwarding)" = 0 ] && echo ipv6-off >> rental
echo "rental started" >> "$CALLS"
bash "{PRE_LAUNCH}"
"""


def test_reboot_with_a_running_rental_has_the_drop_before_the_rental_starts(tmp_path):
    result, calls, _ = _run(tmp_path, BOOT)
    assert (tmp_path / "rental").read_text().split() == ["drop", "ipv6-off"]
    assert calls.index(f"iptables -I DOCKER-USER {DROP}") < calls.index("rental started")
    assert result.returncode == 0, result.stderr


def _load_compose_hash():
    # as test_tdx_compose_hash_whitelist: scripts/ is not a package
    spec = importlib.util.spec_from_file_location(
        "compose_hash", APP.parent / "scripts" / "compose_hash.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_measured_app_config_runs_init_script_as_dstacks_init_script():
    # dstack runs app-compose.json's init_script in dstack-prepare.service, before docker.service
    app_compose = json.loads(_load_compose_hash().measured_app_compose())
    assert app_compose["init_script"] == INIT.read_text(encoding="utf-8")
    assert "iptables -I DOCKER-USER -d " in app_compose["init_script"]


def test_boot_stops_when_any_docker_network_has_ipv6(tmp_path):
    result, _, _ = _run(tmp_path, PRE_LAUNCH, docker_v6="true")
    assert result.returncode != 0
    assert "docker network with IPv6" in result.stderr


FAULTS = [{"iptables_fails": True}, {"route": ""}, {"v6_write_sticks": False}]


@pytest.mark.parametrize("script, fault", [(s, f) for s in (INIT, PRE_LAUNCH) for f in FAULTS])
def test_boot_stops_when_the_host_cannot_be_kept_off(tmp_path, script, fault):
    result, _, _ = _run(tmp_path, script, **fault)
    assert result.returncode != 0


@pytest.mark.parametrize("script", [INIT, PRE_LAUNCH])
def test_boot_without_an_ipv6_stack_goes_on(tmp_path, script):
    result, calls, _ = _run(tmp_path, script, v6_forwarding=None)
    assert result.returncode == 0, result.stderr
    assert not [c for c in calls if c.startswith("sysctl -w")]
