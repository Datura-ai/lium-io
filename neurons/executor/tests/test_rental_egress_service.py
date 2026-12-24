"""DAH-6855: the executor applies the rental egress rules itself, from the one source the validator reads them by."""
from types import SimpleNamespace

from services import rental_egress_service as service

from datura import rental_egress as rules

NET_ID = "0123456789abcdef" * 4
POD = "pod_00000000-0000-4000-8000-00000000000a"

POD_NET_ID = "fedcba9876543210" * 4


def _is_generation_read(command: str) -> bool:
    return rules.HOST_GENERATION in command and "G=$(cat" not in command


def _host(calls, *, network=f"{NET_ID} <no value>", network_rc=0, names="", labelled=""):
    """The commands the shared apply runs, answered as a host with the rental network, `names` running and the pod
    bridges `labelled` (network IDs)."""

    async def run(command):
        calls.append(command)
        if _is_generation_read(command):
            return SimpleNamespace(exit_status=0, stdout="0\n", stderr="")
        if "network ls" in command:
            return SimpleNamespace(exit_status=0, stdout=labelled, stderr="")
        if "network inspect" in command and ".Driver" in command:
            return SimpleNamespace(exit_status=0, stdout=f"{POD_NET_ID} bridge <no value>\n", stderr="")
        if "docker ps" in command:
            return SimpleNamespace(exit_status=0, stdout=names, stderr="")
        if "network inspect" in command:
            stderr = "Error response from daemon: network lium-rentals not found" if network_rc else ""
            return SimpleNamespace(exit_status=network_rc, stdout=network, stderr=stderr)
        if "docker inspect" in command:
            return SimpleNamespace(exit_status=0, stdout="", stderr="")
        return SimpleNamespace(exit_status=0, stdout="", stderr="")

    return run


def test_the_executor_runs_the_same_rule_commands_the_validator_sends(monkeypatch):
    """Parity: the executor's apply is the shared module's, so its helper is byte for byte the one the validator runs
    over SSH for the same host (chains, swap, host lock and bound included)."""
    calls: list[str] = []
    monkeypatch.setattr(service, "run_local", _host(calls, names=f"{POD} "))

    assert service.apply_once() is True

    helper = calls[-1]
    # applied only if no other writer (a validator's pre-start guard) changed the rules since this inventory
    assert helper == rules._helper(rules.link_local_drop_script("br-0123456789ab", [], counted=[]), "0")
    assert rules.HOST_LOCK in helper and all(chain in helper for chain in rules.CHAINS)
    assert f"-d {rules.LINK_LOCAL_CIDR}" in helper and "! --dport 53 -j DROP" in helper
