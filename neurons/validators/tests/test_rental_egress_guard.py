"""Running rental containers get the link-local egress drop that builds already have."""

import asyncio
import contextlib
from types import SimpleNamespace

import pytest
from datura.rental_egress import (
    CHAINS,
    LINK_LOCAL_CIDR,
    link_local_drop_script,
)
from services.task.checks import rental_egress_guard

from datura import rental_egress

pytestmark = pytest.mark.real_first_rules_read


@pytest.fixture(autouse=True)
def _an_executor_without_the_capability(monkeypatch):
    """Every test here is an older executor's (the SSH write path) unless it sets the capability itself."""

    async def advertised(ctx):
        return set()

    monkeypatch.setattr(rental_egress_guard, "advertised_capabilities", advertised)


NET_ID = "0123456789abcdef" * 4
LEGACY_NET_ID = "fedcba9876543210" * 4


def test_script_rebuilds_the_rules_in_a_fresh_chain_and_swaps_it_in():
    full = link_local_drop_script("br-0123456789ab", ["docker0"])
    script = full[: full.index("if [ ! -d ")]  # the rules; the boot copy after them is the same text again
    for match in ("-i br-0123456789ab", "-i docker0"):
        for proto in ("tcp", "udp"):
            assert f"$IPT -A $NEW {match} -d {LINK_LOCAL_CIDR} -p {proto} ! --dport 53 -j DROP" in script
    # the new chain is flushed and filled before its jump goes in; then every jump to the old one is removed
    order = [
        "$IPT -F $NEW",
        "$IPT -A $NEW",
        "$IPT -I DOCKER-USER -j $NEW",
        '$IPT -I FORWARD "$AT" -j $FNEW',
        "$IPT -D DOCKER-USER -j $OLD",
        "$IPT -D FORWARD -j $FOLD",
        "$IPT -F $OLD",
    ]
    assert [script.index(step) for step in order] == sorted(script.index(step) for step in order)
    assert all(chain in script for chain in CHAINS + rental_egress.FORWARD_CHAINS)
    assert " -s " not in script  # never by source: a renter with NET_ADMIN can add another address
    assert "exit 3" in script  # no DOCKER-USER chain is reported, not ignored
    # only link-local DROP rules: private ranges stay reachable
    # each drop in both guards; FORWARD's chain never jumps to DOCKER-USER
    assert script.count(" -d ") == 8 and script.count(f"-d {LINK_LOCAL_CIDR} ") == 8
    assert "-A $FNEW" not in script.replace("-A $FNEW -i ", "")


# `iptables -S <chain>` as the host prints it: options in its own order, with the -m module the rule loads.
def _listed(chain, bridge):
    return "".join(
        f"-A {chain} -d {LINK_LOCAL_CIDR} -i {bridge} -p {p} -m {p} ! --dport 53 -j DROP\n" for p in ("tcp", "udp")
    )


def _executor(events, capable):
    """The executor's /version and its signed apply endpoint, as the create sees them; capable "no-answer" advertises
    the capability and its apply answers False (a timeout or a non-200)."""

    class Client:
        def __init__(self, keypair, **kwargs):
            pass

        async def advertised(self, executor_info):
            return SimpleNamespace(capabilities={rental_egress.RENTAL_EGRESS_CAPABILITY} if capable else set())

        async def apply_rental_egress(self, executor_info, miner_hotkey):
            events.append(("apply", miner_hotkey))
            return capable != "no-answer"

    return Client


_RUNNING_POD = "pod_12345678-1234-1234-1234-123456789abc"
# a concurrent create's own bridge, made before its apply ran: labelled, no rental on it yet, no rules
FRESH_NET_ID = "00112233445566778899aabbccddeeff" * 2


def _reads(events, answer):
    """The read's own SSH connection on a host with the template and one running pod's own bridge: True rules present
    on both, False the pod's bridge missing, None unreadable, "stalled" a rules read that never answers, "unopened" a
    dial that never answers, "fresh" both present and another create's new bridge with none yet, "no-boot" both present
    and the boot copy not loaded."""
    fresh = answer == "fresh"

    class Connection:
        async def run(self, command):
            if "network ls" in command:  # one pod's own bridge
                ids = [LEGACY_NET_ID] + ([FRESH_NET_ID] if fresh else [])
                return SimpleNamespace(exit_status=0, stdout="".join(f"{i}\n" for i in ids), stderr="")
            if "network inspect" in command and ".Driver" in command:
                ids = [LEGACY_NET_ID] + ([FRESH_NET_ID] if fresh else [])
                return SimpleNamespace(exit_status=0, stdout="".join(f"{i} bridge <no value>\n" for i in ids), stderr="")
            if "network inspect" in command:
                return SimpleNamespace(exit_status=0, stdout=f"{NET_ID} <no value>", stderr="")
            if ".State.Running" in command:  # the pod runs on its own bridge
                return SimpleNamespace(exit_status=0, stdout=f"{LEGACY_NET_ID} ", stderr="")
            if "docker ps" in command:
                return SimpleNamespace(exit_status=0, stdout=f"{_RUNNING_POD}\n", stderr="")
            if "boot restore not installed" in command and answer is not None and answer != "stalled":
                # the boot copy is in place, except on "no-boot": live rules present, the boot copy not loaded
                line = "boot restore not installed: docker.service drop-in not loaded\n" if answer == "no-boot" else ""
                return SimpleNamespace(exit_status=0, stdout=line, stderr="")
            events.append(("read", rental_egress.HOST_LOCK in command))
            if answer == "stalled":
                await asyncio.Event().wait()
            if answer is None:
                return SimpleNamespace(exit_status=4, stdout="", stderr="DOCKER-USER not readable")
            pod_bridge = f"br-{LEGACY_NET_ID[:12]}"
            listed = f"-N {CHAINS[0]}\n" + _listed(CHAINS[0], "br-0123456789ab")
            present = answer is True or answer in ("no-boot", "fresh")
            listed += _listed(CHAINS[0], pod_bridge) if present else ""
            return SimpleNamespace(exit_status=0, stdout=listed, stderr="")

        def abort(self):
            events.append(("aborted", True))

        async def _make_global_request(self, request):
            pass

    @contextlib.asynccontextmanager
    async def connect():
        if answer == "unopened":
            await asyncio.Event().wait()
        yield Connection()

    return connect


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("capable", "answer", "outcome", "expected"),
    [
        # the read's own connection is aborted once it is done: nothing more runs on it
        (True, True, "executor", ["apply", "read", "aborted"]),
        # missing after the executor's write: the first confirmed miss refuses before anything on the node changes,
        # with no second write and read of the validator's own
        (True, False, "refused", ["apply", "read", "aborted"]),
        (True, None, "executor", ["apply", "read", "aborted"]),  # unreadable: fail-open, as the guard
        (True, "stalled", "executor", ["apply", "read", "aborted"]),  # bounded, its connection aborted
        (True, "unopened", "executor", ["apply"]),  # a dial that never answers: bounded, proceeds
        # an older executor: the validator writes them on the read's own connection and reads them back, before
        # anything on the node changes (an edit's park included); a confirmed miss refuses
        (False, False, "refused", ["write", "read", "aborted"]),
        (False, True, "validator", ["write", "read", "aborted"]),
        # live rules, boot copy not in place: refused, as the pre-start guard would
        (True, "no-boot", "refused", ["apply", "read", "aborted"]),
        # PR review on lio#2544: another create's new bridge, whose apply has not run yet, is that create's to read
        (True, "fresh", "executor", ["apply", "read", "aborted"]),
        # the executor's apply answered False: not applied, so only a clean read lets the create go on
        ("no-answer", True, "executor", ["apply", "read", "aborted"]),
        ("no-answer", None, "unread", ["apply", "read", "aborted"]),
        ("no-answer", "unopened", "unread", ["apply"]),
    ],
    ids=[
        "written-then-present",
        "still-missing",
        "unreadable",
        "stalled-read",
        "unopened-channel",
        "older-executor-still-missing",
        "older-executor-written",
        "boot-copy-missing",
        "concurrent-create-bridge",
        "apply-unanswered-then-present",
        "apply-unanswered-then-unreadable",
        "apply-unanswered-then-unopened",
    ],
)
async def test_a_rental_container_never_starts_before_a_capable_executor_has_written_its_rules(
    monkeypatch, capable, answer, outcome, expected
):
    # PR review: the create has the executor write the rules (synchronously) and reads every rental bridge back, a
    # pod's own included, before anything on the node changes; the read has a deadline
    from services import docker_service

    events = []
    monkeypatch.setattr(docker_service, "ExecutorApiClient", _executor(events, capable))
    monkeypatch.setattr(docker_service, "HELPER_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(docker_service, "_OWN_SSH_CONNECTION_MARGIN_SEC", 0)

    async def write(run):
        events.append(("write", True))
        return {}, None

    monkeypatch.setattr(docker_service, "apply_rules", write, raising=False)  # the "write" events prove it is used
    call = docker_service.require_rental_egress_rules(_reads(events, answer), SimpleNamespace(), None, "miner-hk")
    if outcome == "refused":
        with pytest.raises(docker_service._RentalEgressRulesMissing) as refused:
            await asyncio.wait_for(call, 5)
        # DAH-8207: a confirmed read is attached for the node's hold
        assert refused.value.read is not None
    elif outcome == "unread":
        with pytest.raises(docker_service.RentalEgressGuardRefused) as refused:
            await asyncio.wait_for(call, 5)
        assert docker_service.failure_step_detail(refused.value, "rental_egress") is None
        assert docker_service.is_host_fault_create_failure("rental_egress", refused.value)
    else:
        # None hands the rules to the validator's own pre-start guard
        assert ((await asyncio.wait_for(call, 5)) is None) == (outcome == "validator")
    assert [e[0] for e in events] == expected
    if capable:
        assert events[0] == ("apply", "miner-hk")
    if "read" in [e[0] for e in events]:
        assert events[1] == ("read", True)  # read under the host lock


ABSENT_NETWORK = "Error response from daemon: network lium-rentals not found"


def _ssh(
    network=f"{NET_ID} <no value>",
    helper_rc=0,
    inspect_rc=0,
    legacy="",
    network_stderr=None,
    pods_rc=0,
    pods_stderr="",
    names="",
    ps_rc=0,
    legacy_nets=f"{LEGACY_NET_ID} bridge docker0",
    legacy_nets_rc=0,
    legacy_nets_stderr="",
    labelled="",
    labelled_rc=0,
    helper_stdout="",
):
    calls: list[str] = []
    if network_stderr is None:
        network_stderr = ABSENT_NETWORK if inspect_rc else ""

    async def run(cmd, *args, **kwargs):
        calls.append(cmd)
        if _is_generation_read(cmd):
            return SimpleNamespace(exit_status=0, stdout="0\n", stderr="")
        if "network ls" in cmd:
            return SimpleNamespace(exit_status=labelled_rc, stdout=labelled, stderr="daemon error" if labelled_rc else "")
        if "docker ps" in cmd:
            return SimpleNamespace(exit_status=ps_rc, stdout=names, stderr="Cannot connect to the Docker daemon" if ps_rc else "")
        if "network inspect" in cmd and ".Driver" in cmd:
            return SimpleNamespace(exit_status=legacy_nets_rc, stdout=legacy_nets, stderr=legacy_nets_stderr)
        if "network inspect" in cmd:
            return SimpleNamespace(exit_status=inspect_rc, stdout=network, stderr=network_stderr)
        if "docker inspect" in cmd:
            return SimpleNamespace(exit_status=pods_rc, stdout=legacy, stderr=pods_stderr)
        # a list is one exit per helper run; its last value repeats
        rc = (helper_rc.pop(0) if len(helper_rc) > 1 else helper_rc[0]) if isinstance(helper_rc, list) else helper_rc
        out = helper_stdout
        if isinstance(out, list):
            out = out.pop(0) if len(out) > 1 else out[0]
        return SimpleNamespace(exit_status=rc, stdout=out, stderr="DOCKER-USER chain not found" if rc else "")

    return SimpleNamespace(run=run, calls=calls)


def _is_generation_read(cmd: str) -> bool:
    return rental_egress_guard.HOST_GENERATION in cmd and "G=$(cat" not in cmd


def _capable(monkeypatch, capabilities=(rental_egress.RENTAL_EGRESS_CAPABILITY,)):
    async def advertised(ctx):
        return set(capabilities)

    monkeypatch.setattr(rental_egress_guard, "advertised_capabilities", advertised)


def _reported(result):
    from services.task.availability import availability_errors

    return [e.reason_code for e in availability_errors([result.event])]


def _missing_codes():
    from services.task.availability import AvailabilityErrorCode

    return [AvailabilityErrorCode.RENTAL_EGRESS_RULES_MISSING]
