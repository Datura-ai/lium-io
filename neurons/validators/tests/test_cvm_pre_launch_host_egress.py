"""The measured CVM boot keeps rental containers off the VM host's services.

app/pre_launch_script.sh runs on the guest before the executor starts. The host's own services answer at the
guest's default gateway; only the guest itself talks to them, never a container. The script must add a
DOCKER-USER rule that drops new connections from containers to that address, turn IPv6 forwarding off so
containers have no IPv6 path to the host, and stop the boot when it cannot do either. Runs the real script
with stub systemctl, docker, ip, sysctl and iptables on PATH; addresses are documentation-range ones.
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
FORWARDING = "net.ipv6.conf.all.forwarding"


def _stub(bin_dir: Path, name: str, body: str) -> None:
    path = bin_dir / name
    path.write_text(f'#!/bin/sh\necho "{name} $*" >> "$CALLS"\n{body}\n')
    path.chmod(0o755)


def _run(
    tmp_path: Path,
    nft_has_chain: bool = True,
    iptables_fails: bool = False,
    route: str = ROUTE,
    v6_forwarding: str | None = "1",
    v6_write_sticks: bool = True,
) -> tuple[subprocess.CompletedProcess, list[str], Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls"
    calls.touch()
    v6 = tmp_path / "v6_forwarding"
    if v6_forwarding is not None:
        v6.write_text(v6_forwarding)
    _stub(bin_dir, "systemctl", "exit 0")
    _stub(bin_dir, "chmod", "exit 0")
    _stub(bin_dir, "docker", 'case "$1" in info) echo \'{"sysbox-runc":{}}\';; esac; exit 0')
    _stub(bin_dir, "ip", f'[ "$*" = "-4 route show default" ] && echo "{route}"\nexit 0')
    # a guest without an IPv6 stack has no forwarding key: `sysctl -n` fails
    write = f'printf 0 > "{v6}"' if v6_write_sticks else ":"
    _stub(
        bin_dir,
        "sysctl",
        f'[ -f "{v6}" ] || exit 1\ncase "$1" in -n) cat "{v6}";; -w) {write};; *) exit 2;; esac',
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
    result, calls, _ = _run(tmp_path, nft_has_chain=nft_has_chain)
    assert result.returncode == 0, result.stderr
    assert f"{backend} {RULE}" in calls


def test_boot_stops_when_the_rule_cannot_be_added(tmp_path):
    result, calls, _ = _run(tmp_path, iptables_fails=True)
    assert result.returncode != 0
    assert f"iptables-nft {RULE}" in calls


def test_boot_stops_without_a_default_gateway(tmp_path):
    result, calls, _ = _run(tmp_path, route="")
    assert result.returncode != 0
    assert not [c for c in calls if " -I DOCKER-USER" in c]


def test_boot_turns_ipv6_forwarding_off(tmp_path):
    result, calls, v6 = _run(tmp_path, v6_forwarding="1")
    assert result.returncode == 0, result.stderr
    assert f"sysctl -w {FORWARDING}=0" in calls
    assert v6.read_text() == "0"


def test_boot_stops_when_ipv6_forwarding_stays_on(tmp_path):
    result, _, _ = _run(tmp_path, v6_forwarding="1", v6_write_sticks=False)
    assert result.returncode != 0


def test_boot_without_an_ipv6_stack_goes_on(tmp_path):
    result, calls, _ = _run(tmp_path, v6_forwarding=None)
    assert result.returncode == 0, result.stderr
    assert not [c for c in calls if c.startswith("sysctl -w")]
