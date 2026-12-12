"""DAH-6855: the executor applies the rental egress rules itself, from the one source the validator reads them by."""

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest
from datura import rental_egress as rules

from services import rental_egress_service as service

NET_ID = "0123456789abcdef" * 4
POD = "pod_00000000-0000-4000-8000-00000000000a"


class _Stop(BaseException):
    """Ends one of the service's forever loops in a test."""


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


def test_every_pods_own_bridge_is_in_the_executors_rules_its_pod_running_or_not(monkeypatch):
    # DAH-6737 per-pod bridges: a stopped or not yet started pod's bridge is guarded before its first packet
    calls: list[str] = []
    monkeypatch.setattr(service, "run_local", _host(calls, labelled=f"{POD_NET_ID}\n"))

    assert service.apply_once() is True
    assert any(f"label={rules.POD_NETWORK_LABEL}=pod" in c for c in calls)
    # its SSH bytes are counted too: one pod per own bridge (DAH-8104)
    pod_bridge = f"br-{POD_NET_ID[:12]}"
    assert calls[-1] == rules._helper(
        rules.link_local_drop_script("br-0123456789ab", [pod_bridge], counted=[pod_bridge]), "0"
    )


def test_nothing_to_guard_removes_stale_rules_like_the_validator(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(service, "run_local", _host(calls, network="", network_rc=1))

    assert service.apply_once() is True
    assert calls[-1] == rules._helper(rules.link_local_cleanup_script(), "0")


@pytest.mark.parametrize(
    ("stderr", "rc", "done"),
    [(rules.NO_IPTABLES, 3, True), ("host lock not taken", 5, False), ("iptables: Resource busy", 4, False)],
    ids=["no-iptables-fail-open", "lock-busy-retried", "iptables-error-retried"],
)
def test_a_failed_apply_never_stops_the_executor_and_is_retried_unless_the_host_cannot_have_it(
    monkeypatch, stderr, rc, done
):
    async def run(command):
        if "nsenter" in command and not _is_generation_read(command):
            return SimpleNamespace(exit_status=rc, stdout="", stderr=stderr)
        return await _host([])(command)

    monkeypatch.setattr(service, "run_local", run)
    assert service.apply_once() is done


def test_an_unread_docker_inventory_keeps_the_rules_and_is_retried(monkeypatch):
    calls: list[str] = []

    async def run(command):
        calls.append(command)
        if _is_generation_read(command):
            return SimpleNamespace(exit_status=0, stdout="0\n", stderr="")
        return SimpleNamespace(exit_status=1, stdout="", stderr="Cannot connect to the Docker daemon")

    monkeypatch.setattr(service, "run_local", run)
    assert service.apply_once() is False
    assert not any(rules.CHAINS[0] in c for c in calls)  # nothing written, nothing removed


def test_at_start_the_rules_are_applied_at_once(monkeypatch):
    """A reboot brings the rentals back before any validator reaches the host: the first apply does not wait."""
    started = {}

    class _Thread:
        def __init__(self, target, args, name, daemon):
            started[name] = (target, args)

        def start(self):
            pass

    monkeypatch.setattr(service.threading, "Thread", _Thread)
    service.start_rental_egress_rules()
    target, (due,) = started["rental-egress-apply"]
    assert set(started) == {"rental-egress-apply", "rental-egress-watch"}

    applied = []

    def apply_once():
        applied.append(due.is_set())
        raise _Stop

    monkeypatch.setattr(service, "apply_once", apply_once)
    monkeypatch.setattr(due, "wait", lambda timeout: pytest.fail("waited before the first apply") if not due.is_set() else True)
    with pytest.raises(_Stop):
        target(due)
    assert applied == [False]  # cleared before the apply, so an event meanwhile triggers the next one


@pytest.mark.parametrize(
    ("event", "due"),
    [
        ({"Type": "network", "Action": "create", "Actor": {"Attributes": {"name": "lium-rentals"}}}, True),
        ({"Type": "container", "Action": "start", "Actor": {"Attributes": {"name": POD}}}, True),
        ({"Type": "container", "Action": "start", "Actor": {"Attributes": {"name": POD.replace("pod_", "filler_")}}}, True),
        ({"Type": "network", "Action": "create", "Actor": {"Attributes": {"name": f"lium-rentals-{POD[4:]}"}}}, True),
        ({"Type": "network", "Action": "create", "Actor": {"Attributes": {"name": "bridge2"}}}, False),
        ({"Type": "network", "Action": "create", "Actor": {"Attributes": {"name": "lium-rentalsx"}}}, False),
        ({"Type": "container", "Action": "start", "Actor": {"Attributes": {"name": "executor"}}}, False),
        ({"Type": "container", "Action": "create", "Actor": {"Attributes": {"name": POD}}}, False),
    ],
    ids=[
        "rental-network-created",
        "pod-started",
        "filler-started",
        "per-pod-rental-network-created",
        "other-network",
        "name-sharing-the-prefix",
        "other-container",
        "pod-created",
    ],
)
def test_the_rental_network_or_a_rental_container_coming_up_triggers_an_apply(monkeypatch, event, due):
    flag = threading.Event()
    seen = []

    class _Client:
        def events(self, decode, since, filters):
            seen.append(filters)
            yield {**event, "time": since + 1}
            raise _Stop

    monkeypatch.setattr(service.docker, "from_env", lambda: _Client())
    with pytest.raises(_Stop):
        service._watch_forever(flag)
    assert flag.is_set() is due
    assert seen == [{"type": ["container", "network"], "event": ["start", "create"]}]


def test_a_dropped_event_stream_reconciles_again(monkeypatch):
    flag = threading.Event()

    def from_env():
        raise ConnectionError("dockerd restarting")

    monkeypatch.setattr(service.docker, "from_env", from_env)
    monkeypatch.setattr(service.time, "sleep", lambda s: (_ for _ in ()).throw(_Stop()))
    with pytest.raises(_Stop):
        service._watch_forever(flag)
    assert flag.is_set()


def test_local_runner_reports_exit_status_and_output():
    result = asyncio.run(service.run_local("echo out; echo err >&2; exit 3"))
    assert (result.exit_status, result.stdout, result.stderr) == (3, "out\n", "err\n")


def test_a_creates_apply_runs_after_the_workers_never_beside_it(monkeypatch):
    # DAH-6855: the signed endpoint and the worker share one lock, so a create arriving mid-run gets its own run
    # afterwards, whose inventory has the network the create just made
    order = []
    worker_running, release = threading.Event(), threading.Event()

    def reconcile():
        order.append(("start", threading.current_thread().name))
        if threading.current_thread().name == "worker":
            worker_running.set()
            release.wait(2)
        order.append(("end", threading.current_thread().name))
        return True

    monkeypatch.setattr(service, "_apply_once", reconcile)
    worker = threading.Thread(target=service.apply_once, name="worker")
    worker.start()
    worker_running.wait(2)
    create = threading.Thread(target=service.apply_once, name="create")
    create.start()
    time.sleep(0.05)
    release.set()
    worker.join(2)
    create.join(2)
    assert order == [("start", "worker"), ("end", "worker"), ("start", "create"), ("end", "create")]


def test_requests_during_an_apply_share_one_that_starts_after_all_of_them(monkeypatch):
    # PR review on lio#2544: a third concurrent create was turned away busy and read back before any apply had seen
    # its network. Requests arriving while one runs now wait for the next, which reads the host after all of them;
    # no request is turned away, and they share one apply and one thread
    arrived, started, release = [], [], threading.Event()

    def reconcile():
        started.append(len(arrived))
        release.wait(2)
        return True

    async def request(n):
        arrived.append(n)
        return await service.requested_apply()

    async def creates():
        first = asyncio.create_task(request(1))
        while not started:
            await asyncio.sleep(0.01)
        rest = [asyncio.create_task(request(n)) for n in (2, 3, 4)]
        await asyncio.sleep(0.05)
        assert started == [1]  # the three wait behind the running apply
        release.set()
        return await asyncio.gather(first, *rest)

    monkeypatch.setattr(service, "_apply_once", reconcile)
    assert asyncio.run(creates()) == [True] * 4
    assert started == [1, 4]  # one more apply, started after all three had asked


def test_a_stalled_inventory_command_times_out_at_its_deadline(monkeypatch):
    # PR review: a Docker CLI stalled on the daemon must not keep the only apply worker past the deadline
    calls = []
    asyncio.run(rules.inventory(_host(calls, names=f"{POD} ")))
    assert calls and all(c.startswith("exec /usr/bin/docker ") for c in calls)

    monkeypatch.setattr(service.rules, "HELPER_TIMEOUT_SECONDS", 0.2)
    started = time.monotonic()
    result = asyncio.run(service.run_local("exec sleep 5"))
    assert result.exit_status == 124
    assert time.monotonic() - started < 2


def test_version_advertises_that_the_executor_applies_the_rules():
    from routes import apis

    body = asyncio.run(apis.get_version())
    assert rules.RENTAL_EGRESS_CAPABILITY == "rental_egress/2" and rules.RENTAL_EGRESS_CAPABILITY in body["capabilities"]
    # a validator not yet updated looks for /1: it reads this executor's full set and never rewrites it smaller
    assert rules.RENTAL_EGRESS_CAPABILITY_V1 in body["capabilities"]
