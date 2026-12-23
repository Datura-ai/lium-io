"""The node's Docker daemon opens no TCP connection to the host's loopback or link-local addresses, except its DNS
resolver and the ports of the mirrors, proxies and insecure registries in its own configuration.

Reconciled with the rental egress rules (services/rental_egress_service.py), and like them fail-open. Private
addresses stay open: a provider's LAN mirror uses one. The rule matches the cgroup of docker.service, which is a new one
after every daemon restart, so each apply writes the chain again.
"""

import re
import subprocess
from contextlib import closing
from urllib.parse import urlsplit

import docker
from core.logger import get_logger

logger = get_logger(__name__)

CHAIN = "LIUM-DOCKERD"
LOCAL_RANGES = {"iptables": ("127.0.0.0/8", "169.254.0.0/16"), "ip6tables": ("::1/128", "fe80::/10")}
# any other default log driver (fluentd, syslog, awslogs) may connect to a local address when a container starts
LOCAL_LOG_DRIVERS = ("json-file", "local", "journald", "none")


def _host(*command: str, stdin: str | None = None) -> str:
    """Run the host's own binary. -C: newer kernels look the rule's cgroup path up in the caller's cgroup namespace."""
    return subprocess.run(
        ["nsenter", "-t", "1", "-m", "-n", "-r", "-C", "--", *command],
        input=stdin, capture_output=True, text=True, timeout=30, check=True,
    ).stdout.strip()


def _configured_ports(info: dict) -> set[int]:
    registries = info.get("RegistryConfig") or {}
    urls = [
        info.get("HttpProxy"),
        info.get("HttpsProxy"),
        *(registries.get("Mirrors") or []),
        *(registries.get("IndexConfigs") or {}),
    ]
    ports = {urlsplit(url if "://" in url else f"//{url}").port for url in urls if url}
    return ports - {None}


def _apply() -> None:
    with closing(docker.from_env()) as client:
        info = client.info()
    if info.get("LoggingDriver") not in LOCAL_LOG_DRIVERS:
        return
    cgroup = _host("systemctl", "show", "-p", "ControlGroup", "--value", "docker.service")
    if not cgroup:
        return
    resolvers = re.findall(r"^\s*nameserver\s+([0-9A-Fa-f.:]+)", _host("cat", "/etc/resolv.conf"), re.MULTILINE)
    ports = [f"-A {CHAIN} -p tcp --dport {port} -j RETURN" for port in sorted(_configured_ports(info))]
    for iptables, ranges in LOCAL_RANGES.items():
        dns = [
            f"-A {CHAIN} -d {resolver} -p tcp --dport 53 -j RETURN"
            for resolver in resolvers
            if (":" in resolver) == (iptables == "ip6tables")
        ]
        refused = [
            f"-A {CHAIN} -d {local} -p tcp -m conntrack --ctstate NEW -m cgroup --path {cgroup} "
            "-j REJECT --reject-with tcp-reset"
            for local in ranges
        ]
        # --noflush leaves every other chain alone and replaces this one in one step
        chain = ["*filter", f":{CHAIN} - [0:0]", *dns, *ports, *refused, "COMMIT", ""]
        _host(f"{iptables}-restore", "-w", "5", "--noflush", stdin="\n".join(chain))
        try:
            _host(iptables, "-w", "5", "-C", "OUTPUT", "-j", CHAIN)
        except subprocess.CalledProcessError:
            _host(iptables, "-w", "5", "-I", "OUTPUT", "-j", CHAIN)


def apply() -> None:
    try:
        _apply()
    except Exception as exc:  # noqa: BLE001 - fail-open: a hardening rule never stops the executor
        logger.warning(f"DOCKER_DAEMON_EGRESS_NOT_APPLIED {exc} {getattr(exc, 'stderr', None) or ''}".strip())
