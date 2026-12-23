"""The node's Docker daemon opens no connection to the host's local addresses, except those it is configured with."""

import subprocess
from types import SimpleNamespace

import pytest

from services import docker_daemon_egress as service

CGROUP = "/system.slice/docker.service"
HOST_ANSWERS = {"systemctl": f"{CGROUP}\n", "cat": "# stub\nnameserver 127.0.0.53\nnameserver fe80::1%eth0\noptions edns0\n"}


def _apply(monkeypatch, *, jump=False, **info) -> list[tuple[str, str | None]]:
    calls = []

    def run(command, *, input, **_):
        line = " ".join(command).partition(" -- ")[2]
        calls.append((line, input))
        if " -C OUTPUT" in line and not jump:
            raise subprocess.CalledProcessError(1, command, stderr="Bad rule")
        return SimpleNamespace(stdout=HOST_ANSWERS.get(line.split()[0], ""))

    client = SimpleNamespace(info=lambda: {"LoggingDriver": "json-file", **info}, close=lambda: None)
    monkeypatch.setattr(service.docker, "from_env", lambda: client)
    monkeypatch.setattr(service.subprocess, "run", run)
    service.apply()
    return calls


def test_new_connections_of_the_docker_service_to_local_addresses_are_refused(monkeypatch):
    calls = _apply(monkeypatch)

    restores = {line.split()[0]: stdin.splitlines() for line, stdin in calls if stdin}
    assert restores["iptables-restore"] == [
        "*filter",
        ":LIUM-DOCKERD - [0:0]",
        "-A LIUM-DOCKERD -d 127.0.0.53 -p tcp --dport 53 -j RETURN",
        *(
            f"-A LIUM-DOCKERD -d {local} -p tcp -m conntrack --ctstate NEW -m cgroup --path {CGROUP} "
            "-j REJECT --reject-with tcp-reset"
            for local in ("127.0.0.0/8", "169.254.0.0/16")
        ),
        "COMMIT",
    ]
    assert restores["ip6tables-restore"][2] == "-A LIUM-DOCKERD -d fe80::1 -p tcp --dport 53 -j RETURN"
    assert "-d ::1/128" in "\n".join(restores["ip6tables-restore"])
    # the other chains of the host stay as they are
    assert all("--noflush" in line for line, stdin in calls if stdin)
    assert [line for line, _ in calls if " -I " in line] == [
        "iptables -w 5 -I OUTPUT -j LIUM-DOCKERD",
        "ip6tables -w 5 -I OUTPUT -j LIUM-DOCKERD",
    ]


def test_a_second_apply_adds_no_second_jump(monkeypatch):
    assert not [line for line, _ in _apply(monkeypatch, jump=True) if " -I " in line]


def test_ports_the_daemon_is_configured_with_stay_open(monkeypatch):
    calls = _apply(
        monkeypatch,
        HttpProxy="http://xxxxx:xxxxx@127.0.0.1:7890",
        HttpsProxy="127.0.0.1:7891",
        RegistryConfig={
            "Mirrors": ["http://localhost:5000/", "https://mirror.example/"],
            "IndexConfigs": {"docker.io": {}, "[::1]:5001": {}},
        },
    )
    rules = next(stdin for _, stdin in calls if stdin).splitlines()
    assert [line.split()[5] for line in rules if line.startswith("-A LIUM-DOCKERD -p tcp --dport")] == ["5000", "5001", "7890", "7891"]


@pytest.mark.parametrize("driver", ["fluentd", "syslog", "awslogs"])
def test_a_daemon_that_ships_logs_over_the_network_is_left_alone(monkeypatch, driver):
    assert _apply(monkeypatch, LoggingDriver=driver) == []


def test_a_failed_apply_never_stops_the_executor(monkeypatch):
    monkeypatch.setattr(service.docker, "from_env", lambda: 1 / 0)
    service.apply()
