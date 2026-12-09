"""The measured CVM boot keeps rental containers off the VM host's services.

app/pre_launch_script.sh runs on the guest before the executor starts. The host's own services answer at the
guest's default gateway; only the guest itself talks to them, never a container. Before the docker restart that
brings back an earlier boot's rentals, the script must add a DOCKER-USER rule that drops new connections from
containers to that address and turn IPv6 forwarding off; once dockerd is back it must find no IPv6 docker network
and turn forwarding off again. It stops the boot when it cannot do any of these. Runs the real script with stub
systemctl, docker, ip, sysctl and iptables on PATH; addresses are documentation-range ones.
"""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "neurons"
    / "executor"
    / "dstacktee"
    / "app"
    / "pre_launch_script.sh"
)
GATEWAY = "192.0.2.1"
ROUTE = f"default via {GATEWAY} dev eth0 proto dhcp src 192.0.2.15 metric 100"
RULE = f"-I DOCKER-USER -d {GATEWAY}/32 -m conntrack --ctstate NEW -j DROP"
SET_V6_OFF = "sysctl -w net.ipv6.conf.all.forwarding=0"
RESTART = "systemctl restart docker"


def _stub(bin_dir: Path, name: str, body: str) -> None:
    path = bin_dir / name
    # printf, not echo: sh's echo stops at the "\c" in the sysbox installer's command
    path.write_text(f'#!/bin/sh\nprintf "%s\\n" "{name} $*" >> "$CALLS"\n{body}\n')
    path.chmod(0o755)


def _run(
    tmp_path: Path,
    nft_has_chain: bool = True,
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
    nft_list = "exit 0" if nft_has_chain else "exit 1"
    insert = "exit 1" if iptables_fails else "exit 0"
    for name, list_rc in (("iptables-nft", nft_list), ("iptables-legacy", "exit 0")):
        _stub(bin_dir, name, f'[ "$1" = "-L" ] && {list_rc}\n{insert}')
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "CALLS": str(calls)}
    result = subprocess.run(
        ["bash", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=30
    )
    return result, calls.read_text().splitlines(), v6


@pytest.mark.parametrize(
    "nft_has_chain, backend", [(True, "iptables-nft"), (False, "iptables-legacy")]
)
def test_boot_drops_new_container_connections_to_the_vm_host(tmp_path, nft_has_chain, backend):
    result, calls, v6 = _run(tmp_path, nft_has_chain=nft_has_chain)
    assert result.returncode == 0, result.stderr
    # both before the restart that brings back an earlier boot's rentals
    assert calls.index(f"{backend} {RULE}") < calls.index(RESTART)
    assert calls.index(SET_V6_OFF) < calls.index(RESTART)
    # and IPv6 forwarding off again once dockerd is up
    assert SET_V6_OFF in calls[calls.index(RESTART) :]
    assert v6.read_text() == "0"


FAULTS = [
    {"iptables_fails": True},
    {"route": ""},
    {"v6_write_sticks": False},
    {"docker_v6": "true"},
]


@pytest.mark.parametrize("fault", FAULTS)
def test_boot_stops_when_the_host_cannot_be_kept_off(tmp_path, fault):
    result, _, _ = _run(tmp_path, **fault)
    assert result.returncode != 0


def test_boot_without_an_ipv6_stack_goes_on(tmp_path):
    result, calls, _ = _run(tmp_path, v6_forwarding=None)
    assert result.returncode == 0, result.stderr
    assert not [c for c in calls if c.startswith("sysctl -w")]
