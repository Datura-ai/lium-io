"""Running rental containers get the link-local egress drop that builds already have."""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import os
import shlex
import subprocess
from types import SimpleNamespace

import pytest
from datura import rental_egress
from datura.rental_egress import (
    CHAINS,
    LINK_LOCAL_CIDR,
    legacy_bridge_inventory,
    legacy_network_ids,
    link_local_cleanup_script,
    helper_command,
    link_local_drop_script,
    locked_script,
    rental_bridge,
)
from services.task import pipeline_factory
from services.task.checks import rental_egress_guard
from services.task.checks.rental_egress_guard import RentalEgressGuardCheck
from services.task.pipeline_factory import (
    _RENTAL_EGRESS_GUARD_IDLE,
    _RENTAL_EGRESS_GUARD_IDLE_READ,
    _RENTAL_EGRESS_GUARD_RENTED,
    PipelineFactory,
)


@pytest.fixture(autouse=True)
def _an_executor_without_the_capability(monkeypatch):
    """Every test here is an older executor's (the SSH write path) unless it sets the capability itself."""

    async def advertised(ctx):
        return set()

    monkeypatch.setattr(rental_egress_guard, "advertised_capabilities", advertised)


NET_ID = "0123456789abcdef" * 4
LEGACY_NET_ID = "fedcba9876543210" * 4
LEGACY = f"{LEGACY_NET_ID} "  # the running legacy pod's network, as `docker inspect` lists it


ABSENT_NETWORK = "Error response from daemon: network lium-rentals not found"
POD_A, POD_B = "pod_00000000-0000-4000-8000-00000000000a", "pod_00000000-0000-4000-8000-00000000000b"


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
    helper_stdout="",
):
    calls: list[str] = []
    if network_stderr is None:
        network_stderr = ABSENT_NETWORK if inspect_rc else ""

    async def run(cmd, *args, **kwargs):
        calls.append(cmd)
        if "docker ps" in cmd:
            return SimpleNamespace(exit_status=ps_rc, stdout=names, stderr="Cannot connect to the Docker daemon" if ps_rc else "")
        if "network inspect" in cmd and ".Driver" in cmd:
            return SimpleNamespace(exit_status=legacy_nets_rc, stdout=legacy_nets, stderr=legacy_nets_stderr)
        if "network inspect" in cmd:
            return SimpleNamespace(exit_status=inspect_rc, stdout=network, stderr=network_stderr)
        if "docker inspect" in cmd:
            return SimpleNamespace(exit_status=pods_rc, stdout=legacy, stderr=pods_stderr)
        return SimpleNamespace(
            exit_status=helper_rc, stdout=helper_stdout, stderr="DOCKER-USER chain not found" if helper_rc else ""
        )

    return SimpleNamespace(run=run, calls=calls)


def _helper_calls(ssh) -> list[str]:
    return [c for c in ssh.calls if "nsenter -t 1 " in c]


def test_script_rebuilds_the_rules_in_a_fresh_chain_and_swaps_it_in():
    script = link_local_drop_script("br-0123456789ab", ["docker0"])
    for match in ("-i br-0123456789ab", "-i docker0"):
        for proto in ("tcp", "udp"):
            assert f"$IPT -A $NEW {match} -d {LINK_LOCAL_CIDR} -p {proto} ! --dport 53 -j DROP" in script
    # the new chain is flushed and filled before its jump goes in; then every jump to the old one is removed
    order = ["$IPT -F $NEW", "$IPT -A $NEW", "$IPT -I DOCKER-USER -j $NEW", "$IPT -D DOCKER-USER -j $OLD", "$IPT -F $OLD"]
    assert [script.index(step) for step in order] == sorted(script.index(step) for step in order)
    assert all(chain in script for chain in CHAINS)
    assert " -s " not in script  # never by source: a renter with NET_ADMIN can add another address
    assert "exit 3" in script  # no DOCKER-USER chain is reported, not ignored
    # only link-local DROP rules: private ranges stay reachable
    assert script.count(" -d ") == 4 and script.count(f"-d {LINK_LOCAL_CIDR} ") == 4


def test_an_ended_legacy_pod_or_a_recreated_network_leaves_no_rule():
    before = link_local_drop_script("br-aaaaaaaaaaaa", ["docker0"])
    after = link_local_drop_script("br-bbbbbbbbbbbb", [])
    assert "br-aaaaaaaaaaaa" not in after and "docker0" not in after
    assert "-i br-aaaaaaaaaaaa" in before


def test_bridge_name_and_legacy_sources_are_parsed_safely():
    net = ipaddress.ip_network(LINK_LOCAL_CIDR)
    assert net.is_link_local and net.prefixlen == 16
    assert rental_bridge(f"{NET_ID} <no value>") == "br-0123456789ab"
    assert rental_bridge(f"{NET_ID} lium0") == "lium0"  # com.docker.network.bridge.name is honoured
    assert rental_bridge(f"{NET_ID} bad;name") == "br-0123456789ab"
    assert rental_bridge("") is None and rental_bridge("Error: no such network") is None
    assert legacy_network_ids(f"{LEGACY_NET_ID} junk;rm {LEGACY_NET_ID} 198.51.100.7 ") == [LEGACY_NET_ID]
    nets = f"{LEGACY_NET_ID} bridge docker0\n{NET_ID} bridge <no value>\n{'a' * 64} host <no value>\n"
    assert legacy_bridge_inventory(SimpleNamespace(exit_status=0, stdout=nets, stderr="")) == ["docker0", "br-0123456789ab"]
    with pytest.raises(rental_egress.InventoryUnknown):
        legacy_bridge_inventory(SimpleNamespace(exit_status=0, stdout="garbage bridge docker0\n", stderr=""))


@pytest.mark.asyncio
async def test_applies_the_drop_in_the_hosts_namespaces_without_any_image(context_factory):
    ssh = _ssh()
    result = await RentalEgressGuardCheck().run(context_factory(ssh=ssh))

    assert result.passed is True
    assert result.event.reason_code == "RENTAL_EGRESS_GUARD_APPLIED"
    [helper] = _helper_calls(ssh)
    assert helper.startswith(f"HOST_NS={shlex.quote(rental_egress.HOST_NS)} exec timeout ")
    # no container: a registry refusing an anonymous pull (Docker Hub's rate limit) can never leave a node unguarded
    assert not any("docker run" in call or "docker pull" in call for call in ssh.calls)
    assert helper.endswith(helper_command(link_local_drop_script("br-0123456789ab", [])))


@pytest.mark.asyncio
async def test_the_lock_and_iptables_resolve_in_the_hosts_root_not_the_executors(context_factory):
    ssh = _ssh()
    await RentalEgressGuardCheck().run(context_factory(ssh=ssh))

    [helper] = _helper_calls(ssh)
    # without the host root two executors on one host take a lock in their own roots: two locks, interleaved swaps
    assert rental_egress.HOST_LOCK.startswith("/proc/1/root/") and rental_egress.HOST_LOCK in helper
    assert "-r" in shlex.split(rental_egress.HOST_NS)


@pytest.mark.asyncio
async def test_runs_once_per_interval(context_factory):
    check = RentalEgressGuardCheck()
    ssh = _ssh()
    ctx = context_factory(ssh=ssh)
    await check.run(ctx)
    second = await check.run(ctx)

    assert len(_helper_calls(ssh)) == 1
    assert second.event.reason_code == "RENTAL_EGRESS_GUARD_SKIPPED"


@pytest.mark.asyncio
async def test_nothing_left_to_guard_removes_our_rules_pulling_a_pruned_image(context_factory):
    ssh = _ssh(network="", inspect_rc=1)
    result = await RentalEgressGuardCheck().run(context_factory(ssh=ssh))

    assert result.passed is True
    [helper] = _helper_calls(ssh)
    assert helper_command(link_local_cleanup_script()) in helper
    script = link_local_cleanup_script()
    for chain in CHAINS:
        assert f"$IPT -D DOCKER-USER -j {chain}" in script and f"$IPT -F {chain}" in script
    assert "-j DROP" not in script and script.endswith("exit 0")


@pytest.mark.asyncio
async def test_a_failed_cleanup_is_retried_next_cycle(context_factory):
    check = RentalEgressGuardCheck()
    ssh = _ssh(network="", inspect_rc=1, helper_rc=3)
    ctx = context_factory(ssh=ssh)
    first = await check.run(ctx)
    await check.run(ctx)

    assert first.passed is True and first.event.reason_code == "RENTAL_EGRESS_GUARD_SKIPPED"
    assert len(_helper_calls(ssh)) == 2


@pytest.mark.asyncio
async def test_helper_failure_is_fail_open(context_factory):
    ssh = _ssh(helper_rc=3)
    result = await RentalEgressGuardCheck().run(context_factory(ssh=ssh))

    assert result.passed is True
    assert result.event.reason_code == "RENTAL_EGRESS_GUARD_NOT_APPLIED"


@pytest.mark.asyncio
async def test_ssh_error_is_fail_open(context_factory):
    async def boom(*a, **k):
        raise ConnectionError("ssh dropped")

    result = await RentalEgressGuardCheck().run(context_factory(ssh=SimpleNamespace(run=boom)))

    assert result.passed is True
    assert result.event.reason_code == "RENTAL_EGRESS_GUARD_NOT_APPLIED"


@pytest.mark.parametrize("build", [PipelineFactory.build_checks, PipelineFactory.build_fast_path_checks])
def test_never_runs_before_a_scored_step(build):
    checks = build()
    names = [type(check).__name__ for check in checks]
    # rented: inside TenantEnforcementCheck's rented halt; idle: after ScoreCheck
    [tenant] = [check for check in checks if type(check).__name__ == "TenantEnforcementCheck"]
    assert tenant.egress_guard is _RENTAL_EGRESS_GUARD_RENTED
    # the idle read right after ScoreCheck, then the completion instance (the pipeline runs it when the run ends)
    assert names[checks.index(_RENTAL_EGRESS_GUARD_IDLE_READ) - 1] == "ScoreCheck"
    assert checks.index(_RENTAL_EGRESS_GUARD_IDLE) == checks.index(_RENTAL_EGRESS_GUARD_IDLE_READ) + 1
    assert names.count("RentalEgressGuardCheck") == 2
    assert _RENTAL_EGRESS_GUARD_IDLE.on_completion and not _RENTAL_EGRESS_GUARD_IDLE_READ.on_completion


def test_not_in_the_dry_run():
    checks = PipelineFactory.build_dry_run_checks()
    assert "RentalEgressGuardCheck" not in [type(check).__name__ for check in checks]
    assert all(getattr(check, "egress_guard", None) is None for check in checks)


def test_both_positions_share_one_cadence():
    assert _RENTAL_EGRESS_GUARD_RENTED._last_run is _RENTAL_EGRESS_GUARD_IDLE._last_run
    assert _RENTAL_EGRESS_GUARD_IDLE_READ._last_run is _RENTAL_EGRESS_GUARD_IDLE._last_run
    assert pipeline_factory._RENTAL_EGRESS_GUARD_LAST_RUN is _RENTAL_EGRESS_GUARD_IDLE._last_run


@pytest.mark.asyncio
@pytest.mark.parametrize("rented", [True, False])
async def test_the_rented_position_guards_only_rented_nodes_and_completion_guards_every_node(
    context_factory, monkeypatch, rented
):
    rental = SimpleNamespace(pods=[SimpleNamespace(docker_container_name="pod")]) if rented else None
    monkeypatch.setattr(rental_egress_guard, "rental_of_this_node", lambda ctx: rental)
    ssh = _ssh()
    ctx = context_factory(ssh=ssh)

    last_run: dict = {}  # shared, as the factory's two instances share it
    at_tenant_enforcement = await RentalEgressGuardCheck(rented_only=True, last_run=last_run).run(ctx)
    assert len(_helper_calls(ssh)) == (1 if rented else 0)
    assert at_tenant_enforcement.event.reason_code == (
        "RENTAL_EGRESS_GUARD_APPLIED" if rented else "RENTAL_EGRESS_GUARD_SKIPPED"
    )
    at_completion = await RentalEgressGuardCheck(last_run=last_run).run(ctx)
    assert len(_helper_calls(ssh)) == 1
    assert at_completion.event.reason_code == (
        "RENTAL_EGRESS_GUARD_SKIPPED" if rented else "RENTAL_EGRESS_GUARD_APPLIED"
    )  # a rented node guarded at TenantEnforcementCheck is within the shared cadence at completion


@pytest.mark.asyncio
async def test_skipped_without_cadence_stamp_when_task_time_is_short(context_factory, monkeypatch):
    check = RentalEgressGuardCheck()
    ssh = _ssh()
    left = rental_egress_guard.HELPER_TIMEOUT_SECONDS + rental_egress_guard.BUDGET_MARGIN_SECONDS - 1
    monkeypatch.setattr(rental_egress_guard, "task_seconds_left", lambda ctx: left)

    result = await check.run(context_factory(ssh=ssh))

    assert result.passed is True and result.event.reason_code == "RENTAL_EGRESS_GUARD_SKIPPED"
    assert ssh.calls == [] and check._last_run == {}
    # the next cycle with time left applies it
    monkeypatch.setattr(rental_egress_guard, "task_seconds_left", lambda ctx: 600)
    await check.run(context_factory(ssh=ssh))
    assert len(_helper_calls(ssh)) == 1


@pytest.mark.asyncio
async def test_a_stalled_inspect_is_cut_off_before_the_deadline_and_the_run_is_kept(context_factory, monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    from services.task.pipeline import CheckResult, Pipeline

    margin = rental_egress_guard.BUDGET_MARGIN_SECONDS
    # enough for the pre-check, then 0.2 s of budget for the remote calls
    left = iter([rental_egress_guard.HELPER_TIMEOUT_SECONDS + margin, margin + 0.2])
    monkeypatch.setattr(rental_egress_guard, "task_seconds_left", lambda ctx: next(left))

    async def stalled(*a, **k):
        await asyncio.Event().wait()

    finalized = []

    class _Finalize:
        check_id = "finalize"
        fatal = True

        async def run(self, ctx):
            finalized.append(True)
            return CheckResult(passed=True, event=rental_egress_guard.render_message(
                rental_egress_guard.Msg.SKIPPED, ctx=ctx, check_id=self.check_id, what={}))

    guard = RentalEgressGuardCheck()
    ctx = context_factory(ssh=SimpleNamespace(run=stalled))
    sink = AsyncMock()
    started = asyncio.get_running_loop().time()
    ok, events, _ = await asyncio.wait_for(Pipeline([_RootLogin(), guard, _Finalize()], sink).run(ctx), timeout=5)

    assert asyncio.get_running_loop().time() - started < 2
    assert ok is True and finalized == [True]
    assert sink.emit.await_args_list[-1].args[0].reason_code == "RENTAL_EGRESS_GUARD_SKIPPED"
    assert guard._last_run == {}  # not a run: the next cycle tries again


@pytest.mark.parametrize("rented", [True, False])
@pytest.mark.parametrize("exit_", ["passed", "fatal", "halt"])
@pytest.mark.asyncio
async def test_the_guard_runs_once_per_cycle_however_the_pipeline_ends(context_factory, monkeypatch, rented, exit_):
    """A fatal check that ends every cycle early (a node short of ports, a GPU count without its details) must not
    leave a rebooted rented node unguarded or keep the last legacy rental's rules: completion guards every node.
    A rented halt has guarded it inside TenantEnforcementCheck, so completion is within the shared cadence. The
    guard's event never becomes the run's, so the verdict is the run's own."""
    from unittest.mock import AsyncMock

    from services.task.pipeline import CheckResult, Pipeline

    rental = SimpleNamespace(pods=[SimpleNamespace(docker_container_name="pod")]) if rented else None
    monkeypatch.setattr(rental_egress_guard, "rental_of_this_node", lambda ctx: rental)
    ssh = _ssh()
    last_run: dict = {}
    rented_guard = RentalEgressGuardCheck(rented_only=True, last_run=last_run)
    ran = []

    class _Step:
        check_id = "step"
        fatal = True

        async def run(self, ctx):
            ran.append(self.check_id)
            if self.check_id == "step" and exit_ == "halt":
                await rented_guard.run(ctx)  # TenantEnforcementCheck's own guard call before its halt
            return CheckResult(
                passed=exit_ != "fatal" or self.check_id != "step",
                halt=exit_ == "halt" and self.check_id == "step",
                event=rental_egress_guard.render_message(
                    rental_egress_guard.Msg.SKIPPED, ctx=ctx, check_id=self.check_id, what={}
                ),
            )

    class _Scored(_Step):
        check_id = "scored"

    sink = AsyncMock()
    completion = RentalEgressGuardCheck(last_run=last_run)
    pipeline = Pipeline([_RootLogin(), _Step(), completion, _Scored()], sink)
    ok, events, _ = await pipeline.run(context_factory(ssh=ssh))

    assert ok is (exit_ != "fatal")
    assert ran == (["step", "scored"] if exit_ == "passed" else ["step"])
    assert [event.check_id for event in events] == ["login", *ran]
    assert sink.emit.await_args_list[-1].args[0].check_id == RentalEgressGuardCheck.check_id
    [helper] = _helper_calls(ssh)
    assert helper.endswith(helper_command(link_local_drop_script("br-0123456789ab", [])))
    assert len(last_run) == 1


class _RootLogin:
    """The run's login check, confirming root: completion steps run only after one."""

    check_id = "login"
    fatal = True

    async def run(self, ctx):
        from services.task.messages import LoginUserMessages
        from services.task.pipeline import CheckResult

        return CheckResult(
            passed=True,
            event=rental_egress_guard.render_message(LoginUserMessages.ROOT, ctx=ctx, check_id=self.check_id, what={}),
        )


@pytest.mark.parametrize("template", ["MISMATCH", "BINDING_UNVERIFIED"])
@pytest.mark.parametrize("rented", [True, False])
@pytest.mark.asyncio
async def test_no_completion_step_touches_a_host_refused_as_another_accounts(
    context_factory, monkeypatch, rented, template
):
    """A hostname pointed at another provider's machine is refused by NodeAccountCheck; that machine may still accept
    the validator's key, so the guard's NET_ADMIN helper must never run there. The same when the machine could not be
    confirmed as the account's (DAH-6539: the account read failed, which a relay can cause)."""
    from unittest.mock import AsyncMock

    from services.task.messages import NodeAccountMessages
    from services.task.pipeline import CheckResult, Pipeline

    rental = SimpleNamespace(pods=[SimpleNamespace(docker_container_name="pod")]) if rented else None
    monkeypatch.setattr(rental_egress_guard, "rental_of_this_node", lambda ctx: rental)
    ssh = _ssh()

    class _NodeAccount:
        check_id = "node.account"
        fatal = True

        async def run(self, ctx):
            return CheckResult(
                passed=False,
                event=rental_egress_guard.render_message(
                    getattr(NodeAccountMessages, template), ctx=ctx, check_id=self.check_id, what={}
                ),
            )

    sink = AsyncMock()
    ok, events, _ = await Pipeline([_NodeAccount(), RentalEgressGuardCheck()], sink).run(context_factory(ssh=ssh))

    assert ok is False and events[-1].reason_code == getattr(NodeAccountMessages, template).reason
    assert ssh.calls == []
    assert RentalEgressGuardCheck.check_id not in [call.args[0].check_id for call in sink.emit.await_args_list]


@pytest.mark.asyncio
async def test_a_running_legacy_rental_off_the_rental_network_is_guarded(context_factory, monkeypatch):
    _legacy_rental(monkeypatch)
    # pod and filler names, labelled or not, parked ones too; anything else on the host is not a rental
    names = f"{POD_A} filler_00000000-0000-4000-8000-00000000000c {POD_B}__prev executor-executor-1 pod_x my-app "
    ssh = _ssh(network="", inspect_rc=1, legacy=LEGACY, names=names)

    result = await RentalEgressGuardCheck(rented_only=True).run(context_factory(ssh=ssh))

    [inspect] = [c for c in ssh.calls if c.startswith("exec /usr/bin/docker inspect")]
    assert inspect.endswith(f"{POD_A} filler_00000000-0000-4000-8000-00000000000c {POD_B}__prev")
    assert ".State.Running" in inspect
    [helper] = _helper_calls(ssh)
    assert helper_command(link_local_drop_script(None, ["docker0"])) in helper
    assert result.event.reason_code == "RENTAL_EGRESS_GUARD_APPLIED"


@pytest.mark.asyncio
async def test_cadence_is_per_miner_and_endpoint_not_per_uuid(context_factory):
    check = RentalEgressGuardCheck()
    ssh = _ssh()
    first = context_factory(ssh=ssh)
    other_miner = first.model_copy(update={"miner_hotkey": "other-miner"})
    other_host = first.model_copy(update={"executor": first.executor.model_copy(update={"address": "203.0.113.9"})})

    for ctx in (first, other_miner, other_host, first):
        await check.run(ctx)

    # same UUID, three hosts: each guarded once; the repeat of the first is within its window
    assert len(_helper_calls(ssh)) == 3


@pytest.mark.asyncio
async def test_apply_and_cleanup_take_the_same_host_lock(context_factory):
    """Two miners reporting one host serialize on one lock file, whichever of apply or cleanup each runs."""
    applied, cleaned = _ssh(), _ssh(network="", inspect_rc=1)
    await RentalEgressGuardCheck().run(context_factory(ssh=applied))
    await RentalEgressGuardCheck().run(context_factory(ssh=cleaned))

    [apply_cmd], [cleanup_cmd] = _helper_calls(applied), _helper_calls(cleaned)
    assert apply_cmd.endswith(helper_command(link_local_drop_script("br-0123456789ab", [])))
    assert cleanup_cmd.endswith(helper_command(link_local_cleanup_script()))
    # the host file the previous release locked too, reached through PID 1's root
    assert rental_egress.HOST_LOCK == "/proc/1/root/run/lock/lium-rental-egress/apply.lock"
    assert rental_egress.HELPER_RUN_SECONDS < rental_egress_guard.HELPER_TIMEOUT_SECONDS


def _legacy_rental(monkeypatch):
    rental = SimpleNamespace(pods=[SimpleNamespace(docker_container_name=name) for name in (POD_A, POD_B)])
    monkeypatch.setattr(rental_egress_guard, "rental_of_this_node", lambda ctx: rental)


@pytest.mark.parametrize("network_present", [True, False])
@pytest.mark.parametrize("rented_first", [True, False])
@pytest.mark.asyncio
async def test_two_registrations_of_one_host_reconcile_the_same_host_wide_set(
    context_factory, monkeypatch, network_present, rented_first
):
    """A registration with no rental of its own must not drop another registration's legacy pod rules."""
    rented_ctx_key = "rented-miner"
    monkeypatch.setattr(
        rental_egress_guard,
        "rental_of_this_node",
        lambda ctx: SimpleNamespace(pods=[SimpleNamespace(docker_container_name=POD_A)])
        if ctx.miner_hotkey == rented_ctx_key
        else None,
    )
    network = dict(network=f"{NET_ID} <no value>") if network_present else dict(network="", inspect_rc=1)
    ssh = _ssh(**network, legacy=LEGACY, names=f"{POD_A} ")  # one host, both registrations see it
    rented = context_factory(ssh=ssh).model_copy(update={"miner_hotkey": rented_ctx_key})
    idle = context_factory(ssh=ssh)
    order = [(rented, True), (idle, False)] if rented_first else [(idle, False), (rented, True)]

    for ctx, rented_only in order:
        await RentalEgressGuardCheck(rented_only=rented_only).run(ctx)

    expected = helper_command(link_local_drop_script("br-0123456789ab" if network_present else None, ["docker0"]))
    assert [expected in helper for helper in _helper_calls(ssh)] == [True, True]


@pytest.mark.parametrize(
    ("ssh_kwargs", "outcome"),
    [
        (dict(legacy=f"{LEGACY_NET_ID} {LEGACY_NET_ID} "), "applied"),
        (dict(network="", inspect_rc=1), "cleaned"),
        (dict(legacy=LEGACY, pods_rc=1, pods_stderr="Error: No such object: pod-b"), "applied"),
        (dict(legacy="", pods_rc=1, pods_stderr="Cannot connect to the Docker daemon at unix:///var/run/docker.sock"), "kept"),
        (dict(legacy="", pods_rc=1, pods_stderr=""), "kept"),
        (dict(network="", inspect_rc=1, network_stderr="Error: context deadline exceeded"), "kept"),
        (dict(network="", inspect_rc=1, network_stderr=""), "kept"),
        (dict(network="garbage", inspect_rc=0), "kept"),
        (dict(ps_rc=1), "kept"),
    ],
    ids=[
        "inventory-read",
        "network-absent-nothing-left",
        "partial-one-pod-gone",
        "pods-inspect-failed",
        "pods-inspect-failed-silently",
        "network-inspect-failed",
        "network-inspect-failed-silently",
        "network-inspect-unreadable",
        "container-list-failed",
    ],
)
@pytest.mark.asyncio
async def test_an_unknown_inventory_keeps_the_rules_and_is_retried(context_factory, monkeypatch, ssh_kwargs, outcome):
    """Explicit absence may reconcile; a failed read must never be taken for an empty host."""
    _legacy_rental(monkeypatch)
    if "network" not in ssh_kwargs:
        ssh_kwargs = dict(ssh_kwargs, network="", inspect_rc=1)  # legacy pods only, so the pods read decides
    ssh_kwargs = dict(ssh_kwargs, names=f"{POD_A} {POD_B} ")
    check = RentalEgressGuardCheck(rented_only=True)
    ssh = _ssh(**ssh_kwargs)

    result = await check.run(context_factory(ssh=ssh))

    helpers = _helper_calls(ssh)
    if outcome == "kept":
        assert helpers == [] and check._last_run == {}
        assert result.event.reason_code == "RENTAL_EGRESS_GUARD_SKIPPED"
    elif outcome == "cleaned":
        [helper] = helpers
        assert helper_command(link_local_cleanup_script()) in helper
    else:
        [helper] = helpers
        assert "-j DROP" in helper and result.event.reason_code == "RENTAL_EGRESS_GUARD_APPLIED"


# A stand-in for iptables: chains are files in $STATE, DOCKER-USER's jumps are lines of DOCKER-USER, and
# FAIL=<flag> makes that operation fail the way a busy or broken xtables would.
_IPTABLES_STUB = r"""#!/bin/sh
op=$1; [ "$op" = -n ] && { op=$2; shift; }
chain=$2
[ "$op" = "${FAIL:-}" ] && [ "$chain" != DOCKER-USER ] && { echo "iptables: Resource temporarily unavailable." >&2; exit 4; }
case "$op" in
  -N|-F|-A|-I|-D|-X) mutating=1 ;;
esac
case "$op" in
  -L) [ -f "$STATE/$chain" ] || { echo "iptables: No chain/target/match by that name." >&2; exit 1; } ;;
  -S) echo "-N DOCKER-USER"; grep -v RETURN "$STATE/DOCKER-USER" | sed 's/^/-A DOCKER-USER -j /' ;;
  -C) grep -qx "$4" "$STATE/DOCKER-USER" ;;
  -D) grep -qx "$4" "$STATE/DOCKER-USER" || exit 1
      awk -v c="$4" '$0 == c && !d { d = 1; next } 1' "$STATE/DOCKER-USER" > "$STATE/t"; mv "$STATE/t" "$STATE/DOCKER-USER" ;;
  -N) [ -f "$STATE/$chain" ] && exit 1; : > "$STATE/$chain" ;;
  -F) grep -qx "$chain" "$STATE/DOCKER-USER" && [ -s "$STATE/$chain" ] && touch "$STATE/FLUSHED_ACTIVE"
      [ -f "$STATE/$chain" ] && : > "$STATE/$chain" ;;
  -A) shift 2; echo "$*" >> "$STATE/$chain" ;;
  -I) { echo "$4"; cat "$STATE/DOCKER-USER"; } > "$STATE/t"; mv "$STATE/t" "$STATE/DOCKER-USER" ;;
  -X) [ -s "$STATE/$chain" ] && exit 1; rm "$STATE/$chain" ;;
  *) exit 2 ;;
esac
rc=$?
if [ -n "${mutating:-}" ] && [ -n "${DIE_AFTER:-}" ]; then
  n=$(( $(cat "$STATE/count" 2>/dev/null || echo 0) + 1 )); echo $n > "$STATE/count"
  [ "$n" -eq "$DIE_AFTER" ] && kill -9 "$(cat "$STATE/run_pid")"
fi
exit $rc
"""


def _run_cleanup(tmp_path, chains_present: bool, fail: str = "") -> tuple[int, list[str]]:
    bin_dir, state = tmp_path / "bin", tmp_path / "state"
    bin_dir.mkdir()
    state.mkdir()
    for name in ("iptables-nft", "iptables-legacy"):
        (bin_dir / name).write_text(_IPTABLES_STUB)
        (bin_dir / name).chmod(0o755)
    (state / "DOCKER-USER").write_text("".join(f"{chain}\n" for chain in CHAINS) if chains_present else "RETURN\n")
    if chains_present:
        for chain in CHAINS:
            (state / chain).write_text("-j DROP\n")
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "STATE": str(state), "FAIL": fail}
    done = subprocess.run(["sh", "-c", link_local_cleanup_script()], env=env, capture_output=True, text=True)
    return done.returncode, sorted(p.name for p in state.iterdir())


@pytest.mark.parametrize(
    ("chains_present", "fail", "rc", "left"),
    [
        (False, "", 0, ["DOCKER-USER"]),  # confirmed absent: nothing to do
        (True, "", 0, ["DOCKER-USER"]),  # removed: jumps, rules and chains gone
        (True, "-X", 4, ["DOCKER-USER", *CHAINS]),  # a chain that will not go is reported
        (True, "-F", 4, ["DOCKER-USER", *CHAINS]),
        (True, "-L", 4, ["DOCKER-USER", *CHAINS]),  # a failed read is not taken for absence
    ],
    ids=["absent", "removed", "delete-failed", "flush-failed", "read-failed"],
)
def test_cleanup_script_accepts_absence_and_reports_a_failed_removal(tmp_path, chains_present, fail, rc, left):
    returncode, state = _run_cleanup(tmp_path, chains_present, fail)
    assert returncode == rc and state == left


@pytest.mark.parametrize("script", ["apply", "cleanup"])
def test_a_failed_chain_probe_is_reported_not_taken_for_an_absent_chain(tmp_path, script):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("iptables-nft", "iptables-legacy", "iptables"):
        (bin_dir / name).write_text("#!/bin/sh\necho 'nsenter: reassociate to namespace: Operation not permitted' >&2\nexit 1\n")
        (bin_dir / name).chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    body = link_local_drop_script("br-0123456789ab", []) if script == "apply" else link_local_cleanup_script()

    done = subprocess.run(["sh", "-c", body], env=env, capture_output=True, text=True)

    assert done.returncode != 0
    assert "Operation not permitted" in done.stderr


_DENIED = "#!/bin/sh\necho 'nsenter: reassociate to namespace: Operation not permitted' >&2\nexit 1\n"
_NO_CHAIN = "#!/bin/sh\necho 'iptables: No chain/target/match by that name.' >&2\nexit 1\n"


@pytest.mark.parametrize(
    ("nft", "script", "rc"),
    [(_DENIED, "apply", 4), (_DENIED, "cleanup", 4), (_NO_CHAIN, "apply", 3), (_NO_CHAIN, "cleanup", 0)],
    ids=["denied-apply", "denied-cleanup", "absent-apply", "absent-cleanup"],
)
def test_a_later_backends_absence_never_hides_an_earlier_failed_probe(tmp_path, nft, script, rc):
    """The last legacy rental stops and the nft probe is refused: legacy and plain iptables saying "no chain" is not
    proof the host has none of our jumps, so cleanup reports it and is retried. Only absence on every backend is 0."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (("iptables-nft", nft), ("iptables-legacy", _NO_CHAIN), ("iptables", _NO_CHAIN)):
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    body = link_local_drop_script("br-0123456789ab", []) if script == "apply" else link_local_cleanup_script()

    done = subprocess.run(["sh", "-c", body], env=env, capture_output=True, text=True)

    assert done.returncode == rc, done.stderr
    assert ("Operation not permitted" in done.stderr) == (nft is _DENIED)


@pytest.mark.parametrize("script", ["apply", "cleanup"])
def test_a_host_iptables_without_the_nft_or_legacy_names_is_used(tmp_path, script):
    """The rules run with the host's own binaries now: an older host ships plain `iptables` only."""
    bin_dir, state = tmp_path / "bin", tmp_path / "state"
    bin_dir.mkdir()
    state.mkdir()
    for name in ("iptables-nft", "iptables-legacy"):  # shadow any on this machine: absent on the modelled host
        (bin_dir / name).write_text("#!/bin/sh\nexit 127\n")
        (bin_dir / name).chmod(0o755)
    (bin_dir / "iptables").write_text(_IPTABLES_STUB)
    (bin_dir / "iptables").chmod(0o755)
    (state / "DOCKER-USER").write_text("RETURN\n")
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "STATE": str(state)}
    body = link_local_drop_script("br-0123456789ab", []) if script == "apply" else link_local_cleanup_script()

    done = subprocess.run(["sh", "-c", body], env=env, capture_output=True, text=True)

    assert done.returncode == 0, done.stderr
    if script == "apply":
        [(_, rules)] = _jumps_and_rules(state)
        assert rules == [f"-i br-0123456789ab -d {LINK_LOCAL_CIDR} -p {p} ! --dport 53 -j DROP" for p in ("tcp", "udp")]


def _jumps_and_rules(state) -> list[tuple[str, list[str]]]:
    jumps = [j for j in (state / "DOCKER-USER").read_text().split() if j in CHAINS]
    return [(j, (state / j).read_text().splitlines()) for j in jumps]


@pytest.mark.parametrize("die_after", range(1, 11))
def test_a_swap_killed_after_any_mutation_is_recovered_without_flushing_the_protection_in_force(tmp_path, die_after):
    """A is in force for the old bridge; a swap to the recreated bridge dies after its n-th mutation, then the next
    run completes. No run may flush a chain DOCKER-USER still jumps to, and the end state is one jump to a chain
    holding exactly the new bridge's rules."""
    bin_dir, state = tmp_path / "bin", tmp_path / "state"
    bin_dir.mkdir()
    state.mkdir()
    for name in ("iptables-nft", "iptables-legacy"):
        (bin_dir / name).write_text(_IPTABLES_STUB)
        (bin_dir / name).chmod(0o755)
    a, b = CHAINS
    old_rules = [f"-i br-aaaaaaaaaaaa -d {LINK_LOCAL_CIDR} -p {p} ! --dport 53 -j DROP" for p in ("tcp", "udp")]
    new_rules = [f"-i br-bbbbbbbbbbbb -d {LINK_LOCAL_CIDR} -p {p} ! --dport 53 -j DROP" for p in ("tcp", "udp")]
    (state / "DOCKER-USER").write_text(f"{a}\nRETURN\n")
    (state / a).write_text("".join(f"{r}\n" for r in old_rules))
    (state / b).write_text("")
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "STATE": str(state)}
    script = link_local_drop_script("br-bbbbbbbbbbbb", [])

    # the stub kills the pid the run started as, never its own $PPID: a shell that execs its last command (bash -c) makes
    # that command's parent the test runner itself
    killable = f'echo $$ > "$STATE/run_pid"; {script}'
    first = subprocess.run(["sh", "-c", killable], env={**env, "DIE_AFTER": str(die_after)}, capture_output=True)
    in_force = _jumps_and_rules(state)
    assert in_force and in_force[0][1] in (old_rules, new_rules)  # something still protects after the kill
    second = subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True)

    assert first.returncode in (0, -9) and second.returncode == 0, second.stderr
    assert not (state / "FLUSHED_ACTIVE").exists()
    [(_, rules)] = _jumps_and_rules(state)
    assert rules == new_rules


@pytest.mark.parametrize("ahead", ["ACCEPT -i eth9", "ACCEPT"])
@pytest.mark.parametrize("die_after", range(1, 9))
def test_a_swap_behind_a_rule_ahead_of_our_jump_never_leaves_the_host_without_one(tmp_path, ahead, die_after):
    """stand check 2544-15: a rule ahead of the jump in force (scoped to another interface, or not) does not make the
    apply take that jump out before the other chain is ready: after any mutation one of our jumps is still there."""
    bin_dir, state = tmp_path / "bin", tmp_path / "state"
    bin_dir.mkdir()
    state.mkdir()
    for name in ("iptables-nft", "iptables-legacy"):
        (bin_dir / name).write_text(_IPTABLES_STUB)
        (bin_dir / name).chmod(0o755)
    a, _b = CHAINS
    rules = [f"-i br-bbbbbbbbbbbb -d {LINK_LOCAL_CIDR} -p {p} ! --dport 53 -j DROP" for p in ("tcp", "udp")]
    (state / "DOCKER-USER").write_text(f"{ahead}\n{a}\nRETURN\n")
    (state / a).write_text("".join(f"{r}\n" for r in rules))
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "STATE": str(state)}
    script = link_local_drop_script("br-bbbbbbbbbbbb", [])

    killable = f'echo $$ > "$STATE/run_pid"; {script}'
    subprocess.run(["sh", "-c", killable], env={**env, "DIE_AFTER": str(die_after)}, capture_output=True)

    assert _jumps_and_rules(state)  # still protected after the kill
    assert not (state / "FLUSHED_ACTIVE").exists()
    subprocess.run(["sh", "-c", script], env=env, check=True)
    [(_, in_force)] = _jumps_and_rules(state)
    assert in_force == rules and (state / "DOCKER-USER").read_text().split("\n")[0] in CHAINS  # back on top


def test_a_failed_read_of_docker_user_changes_nothing(tmp_path):
    bin_dir, state = tmp_path / "bin", tmp_path / "state"
    bin_dir.mkdir()
    state.mkdir()
    stub = _IPTABLES_STUB.replace('  -S) echo', '  -S) [ -n "${FAIL_S:-}" ] && exit 4; echo')
    for name in ("iptables-nft", "iptables-legacy"):
        (bin_dir / name).write_text(stub)
        (bin_dir / name).chmod(0o755)
    a, _b = CHAINS
    (state / "DOCKER-USER").write_text(f"{a}\n")
    (state / a).write_text("-j DROP\n")
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "STATE": str(state), "FAIL_S": "1"}

    done = subprocess.run(["sh", "-c", link_local_drop_script("br-bbbbbbbbbbbb", [])], env=env, capture_output=True)

    assert done.returncode == 4 and _jumps_and_rules(state) == [(a, ["-j DROP"])]


# An iptables that records each call and whether the host lock was free at that moment; -C and -D find nothing.
# With SLOW=<op>, that call marks its start, runs for 3 s and marks its end.
_LOCK_PROBE_STUB = r"""#!/bin/sh
flock -n "$LOCK" true && echo UNLOCKED >> "$STATE/log"
echo "$*" >> "$STATE/log"
[ "$1" = "${SLOW:-}" ] && { echo $$ > "$STATE/started"; sleep 3; touch "$STATE/done"; }
case "$1" in -C|-D) exit 1 ;; esac
exit 0
"""


def _probe(tmp_path, monkeypatch, slow=""):
    bin_dir, state = tmp_path / "bin", tmp_path / "state"
    bin_dir.mkdir()
    state.mkdir()
    for name in ("iptables-nft", "iptables-legacy"):
        (bin_dir / name).write_text(_LOCK_PROBE_STUB)
        (bin_dir / name).chmod(0o755)
    lock = str(tmp_path / "egress.lock")
    monkeypatch.setattr(rental_egress, "HOST_LOCK", lock)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "STATE": str(state), "LOCK": lock, "SLOW": slow}
    return state, lock, env


@pytest.mark.parametrize("script", ["apply", "cleanup"])
def test_every_iptables_call_of_the_helper_runs_under_the_host_lock(tmp_path, monkeypatch, script):
    state, _lock, env = _probe(tmp_path, monkeypatch)
    body = link_local_drop_script("br-0123456789ab", ["docker0"]) if script == "apply" else ""
    body = body or link_local_cleanup_script()

    done = subprocess.run(["sh", "-c", locked_script(body)], env=env, capture_output=True, text=True)

    log = (state / "log").read_text().splitlines()
    assert done.returncode == 0, done.stderr
    assert len(log) > 3 and "UNLOCKED" not in log


def test_a_held_lock_is_waited_for_and_never_skipped(tmp_path, monkeypatch):
    state, lock, env = _probe(tmp_path, monkeypatch)
    monkeypatch.setattr(rental_egress, "LOCK_WAIT_SECONDS", 1)
    with open(lock, "w") as held:
        import fcntl

        fcntl.flock(held, fcntl.LOCK_EX)
        script = locked_script(link_local_cleanup_script())
        done = subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True)

    assert done.returncode == 5 and not (state / "log").exists()


@pytest.mark.parametrize("kills", ["group", "shell-only"])
def test_the_helper_bound_cannot_free_the_lock_while_a_mutation_runs(tmp_path, monkeypatch, kills):
    """Killed at its bound mid-swap: GNU timeout kills the whole group, busybox's (modelled by --foreground) only the
    shell, leaving the running iptables call; that call still holds the lock until it ends, and in the container the
    host it ends on its own. Either way the lock is never free while a mutation runs."""
    import time

    state, lock, env = _probe(tmp_path, monkeypatch, slow="-I")
    monkeypatch.setattr(rental_egress, "HELPER_RUN_SECONDS", 1)
    command = helper_command(link_local_drop_script("br-0123456789ab", []))
    if kills == "shell-only":
        command = command.replace("timeout -s KILL", "timeout --foreground -s KILL", 1)

    # no pipes: an orphaned call holding them would make run() wait for it
    done = subprocess.run(["sh", "-c", command], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert done.returncode != 0 and (state / "started").exists()

    deadline = time.monotonic() + 6
    while subprocess.run(["flock", "-n", lock, "true"]).returncode != 0 and time.monotonic() < deadline:
        time.sleep(0.05)
    finished_when_freed = (state / "done").exists()
    calls_when_freed = (state / "log").read_text()
    time.sleep(3.5)  # past the slow call's own end

    # once the lock is free nothing touches iptables any more: the call had ended, or it was killed with the helper
    assert (state / "log").read_text() == calls_when_freed
    assert finished_when_freed or not (state / "done").exists()
    # busybox kills only the shell, and so does a plain uutils timeout (Ubuntu 26.04's): the call outlived it and kept
    # the lock until it ended. Only GNU timeout kills the whole group, so the call never finished
    version = subprocess.run(["timeout", "--version"], capture_output=True, text=True).stdout.splitlines()[:1]
    assert finished_when_freed == (kills == "shell-only" or "GNU coreutils" not in str(version)), version


# The host root as the executor reaches it through nsenter: only iptables is there, no shell or coreutils.
_HOST_NSENTER_STUB = r"""#!/bin/sh
while [ "$1" != -- ]; do shift; done; shift
echo "$1" >> "$STATE/host_exec"
case "$1" in
  iptables*) exec "$@" ;;
  *) echo "nsenter: failed to execute $1: No such file or directory" >&2; exit 127 ;;
esac
"""


@pytest.mark.parametrize("script", ["apply", "cleanup"])
def test_the_helper_runs_only_iptables_in_the_host_root(tmp_path, monkeypatch, script):
    """A host root without /bin/sh or timeout still gets the rules: the shell, lock and bound are the executor's."""
    bin_dir, state = tmp_path / "bin", tmp_path / "state"
    bin_dir.mkdir()
    state.mkdir()
    for name, body in (("iptables-nft", _IPTABLES_STUB), ("iptables-legacy", _IPTABLES_STUB), ("nsenter", _HOST_NSENTER_STUB)):
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    (state / "DOCKER-USER").write_text("RETURN\n")
    monkeypatch.setattr(rental_egress, "HOST_LOCK", str(tmp_path / "lock" / "apply.lock"))
    body = link_local_drop_script("br-0123456789ab", []) if script == "apply" else link_local_cleanup_script()
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "STATE": str(state)}

    done = subprocess.run(["bash", "-c", rental_egress._helper(body)], env=env, capture_output=True, text=True)

    assert done.returncode == 0, done.stderr
    assert set((state / "host_exec").read_text().split()) == {"iptables-nft"}
    if script == "apply":
        [(_, rules)] = _jumps_and_rules(state)
        assert rules == [f"-i br-0123456789ab -d {LINK_LOCAL_CIDR} -p {p} ! --dport 53 -j DROP" for p in ("tcp", "udp")]



# DAH-6855: an executor that applies the rules itself; the validator only reads them back.


def _capable(monkeypatch, capabilities=(rental_egress.RENTAL_EGRESS_CAPABILITY,)):
    async def advertised(ctx):
        return set(capabilities)

    monkeypatch.setattr(rental_egress_guard, "advertised_capabilities", advertised)


# `iptables -S <chain>` as the host prints it: options in its own order, with the -m module the rule loads.
def _listed(chain, bridge):
    return "".join(
        f"-A {chain} -d {LINK_LOCAL_CIDR} -i {bridge} -p {p} -m {p} ! --dport 53 -j DROP\n" for p in ("tcp", "udp")
    )


# the host lock is taken by reads too (a read never interleaves a chain swap), so it is not a write
_MUTATING = (" -A ", " -I ", " -D ", " -F ", " -N ", " -X ")


def _read_only(ssh) -> bool:
    return all(not any(op in call for op in _MUTATING) for call in _helper_calls(ssh))


@pytest.mark.asyncio
async def test_rules_in_place_on_a_capable_executor_are_read_and_never_written(context_factory, monkeypatch):
    _capable(monkeypatch)
    ssh = _ssh(helper_stdout=f"-N {CHAINS[0]}\n" + _listed(CHAINS[0], "br-0123456789ab"))
    check = RentalEgressGuardCheck(on_completion=False)

    result = await check.run(context_factory(ssh=ssh))

    assert result.event.reason_code == "RENTAL_EGRESS_GUARD_PRESENT"
    assert result.event.what_we_saw["missing"] == [] and result.event.what_we_saw["bridge"] == "br-0123456789ab"
    [read] = _helper_calls(ssh)
    assert _read_only(ssh) and rental_egress.HOST_LOCK in read
    assert check._last_run  # read once per interval while they are in place


@pytest.mark.asyncio
@pytest.mark.parametrize("listed", ["", f"-N {CHAINS[1]}\n", _listed(CHAINS[0], "br-ffffffffffff")])
async def test_rules_missing_on_a_capable_executor_are_an_availability_error_read_again_next_cycle(
    context_factory, monkeypatch, listed
):
    from services.task.availability import AvailabilityErrorCode, availability_errors

    _capable(monkeypatch)
    ssh = _ssh(helper_stdout=listed)
    check = RentalEgressGuardCheck(rented_only=True)
    monkeypatch.setattr(
        rental_egress_guard,
        "rental_of_this_node",
        lambda ctx: SimpleNamespace(pods=[SimpleNamespace(docker_container_name="pod")]),
    )

    result = await check.run(context_factory(ssh=ssh))

    assert result.passed is True  # a running rental is kept; the node only takes no new one
    [error] = availability_errors([result.event])
    assert error.reason_code == AvailabilityErrorCode.RENTAL_EGRESS_RULES_MISSING
    assert error.what_we_saw["missing"] == ["br-0123456789ab"]
    assert _read_only(ssh)
    assert check._last_run == {}  # read again on the next cycle, so the error stands only while they are missing

    # PR review: the confirmed miss stands through an unread cycle and a skipped one, and only a read that finds
    # the rules present clears it
    def reported(result):
        return [e.reason_code for e in availability_errors([result.event])]

    unread = await check.run(context_factory(ssh=_ssh(helper_rc=4)))
    monkeypatch.setattr(rental_egress_guard, "task_seconds_left", lambda ctx: 0)
    skipped = await check.run(context_factory(ssh=_ssh()))
    monkeypatch.setattr(rental_egress_guard, "task_seconds_left", lambda ctx: 600)
    present = f"-N {CHAINS[0]}\n" + _listed(CHAINS[0], "br-0123456789ab")
    recovered = await check.run(context_factory(ssh=_ssh(helper_stdout=present)))
    missing = [AvailabilityErrorCode.RENTAL_EGRESS_RULES_MISSING]
    assert [reported(r) for r in (result, unread, skipped, recovered)] == [missing, missing, missing, []]
    assert check._missing == {}


@pytest.mark.asyncio
async def test_a_failed_read_is_fail_open_and_never_hides_the_node(context_factory, monkeypatch):
    from services.task.availability import availability_errors

    _capable(monkeypatch)
    ssh = _ssh(helper_rc=3)  # no DOCKER-USER chain: the executor could not apply them either

    result = await RentalEgressGuardCheck(on_completion=False).run(context_factory(ssh=ssh))

    assert result.event.reason_code == "RENTAL_EGRESS_GUARD_NOT_READ"
    assert availability_errors([result.event]) == [] and _read_only(ssh)


@pytest.mark.asyncio
async def test_a_capable_executor_with_nothing_to_guard_reads_nothing_and_cleans_nothing(context_factory, monkeypatch):
    _capable(monkeypatch)
    ssh = _ssh(network="", inspect_rc=1)

    result = await RentalEgressGuardCheck(on_completion=False).run(context_factory(ssh=ssh))

    assert result.event.reason_code == "RENTAL_EGRESS_GUARD_SKIPPED" and _helper_calls(ssh) == []


@pytest.mark.asyncio
async def test_the_completion_instance_never_touches_a_capable_executors_host(context_factory, monkeypatch):
    _capable(monkeypatch)
    ssh = _ssh()
    check = RentalEgressGuardCheck()

    result = await check.run(context_factory(ssh=ssh))

    assert result.event.what_we_saw["reason"] == "applied by the executor; read in the run"
    assert ssh.calls == [] and check._last_run == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("capabilities", [(), ("local_verify/1",)])
async def test_an_older_executor_keeps_the_ssh_write_path_and_is_never_hidden_for_its_age(
    context_factory, monkeypatch, capabilities
):
    from services.task.availability import availability_errors

    # PR review: a slow /version (10 s of a 125 s budget) must not cost the older executor its write, so the
    # in-run check writes within the capability read's deadline and the completion one only falls back
    left = [125]

    async def slow_advertised(ctx):
        left[0] -= 10
        return set(capabilities)

    monkeypatch.setattr(rental_egress_guard, "advertised_capabilities", slow_advertised)
    monkeypatch.setattr(rental_egress_guard, "task_seconds_left", lambda ctx: left[0])
    last_run: dict = {}
    in_run = RentalEgressGuardCheck(on_completion=False, last_run=last_run)
    at_completion = RentalEgressGuardCheck(last_run=last_run)
    ssh = _ssh()
    ctx = context_factory(ssh=ssh)

    written = await in_run.run(ctx)
    fallback = await at_completion.run(ctx)

    assert written.event.reason_code == "RENTAL_EGRESS_GUARD_APPLIED"
    assert fallback.event.reason_code == "RENTAL_EGRESS_GUARD_SKIPPED"
    [helper] = _helper_calls(ssh)
    assert "-j DROP" in helper and rental_egress.HOST_LOCK in helper
    assert availability_errors([written.event, fallback.event]) == []


@pytest.mark.asyncio
async def test_the_completion_check_writes_when_the_run_ended_before_the_in_run_one(context_factory, monkeypatch):
    _capable(monkeypatch, ())
    ssh = _ssh()
    written = await RentalEgressGuardCheck(last_run={}).run(context_factory(ssh=ssh))
    assert written.event.reason_code == "RENTAL_EGRESS_GUARD_APPLIED" and len(_helper_calls(ssh)) == 1


def test_missing_rules_accepts_the_hosts_listing_and_nothing_weaker():
    bridges = ["br-0123456789ab", "docker0"]
    full = _listed(CHAINS[0], "br-0123456789ab") + _listed(CHAINS[0], "docker0")
    assert rental_egress.missing_rules(full, bridges) == []
    # our own append form, as the test iptables keeps it
    appended = "".join(f"-A X {rental_egress.drop_rule(b, p)}\n" for b in bridges for p in ("tcp", "udp"))
    assert rental_egress.missing_rules(appended, bridges) == []
    assert rental_egress.missing_rules(_listed(CHAINS[0], "docker0"), bridges) == ["br-0123456789ab"]
    udp_only = _listed(CHAINS[0], "docker0").splitlines()[1]
    assert rental_egress.missing_rules(udp_only, ["docker0"]) == ["docker0"]
    narrowed = full.replace("-i docker0 -p tcp", "-i docker0 -s 192.0.2.2/32 -p tcp")
    assert rental_egress.missing_rules(narrowed, bridges) == ["docker0"]
    wider_dns = full.replace("! --dport 53", "! --dport 443", 1)
    assert rental_egress.missing_rules(wider_dns, bridges) == ["br-0123456789ab"]
    # a rule that lets traffic through ahead of a drop takes it out of force (stand check)
    for shadow in (f"-A {CHAINS[0]} -j ACCEPT\n", f"-A {CHAINS[0]} -s 192.0.2.0/24 -j RETURN\n"):
        assert rental_egress.missing_rules(shadow + full, bridges) == bridges
    between = _listed(CHAINS[0], "br-0123456789ab") + f"-A {CHAINS[0]} -j RETURN\n" + _listed(CHAINS[0], "docker0")
    assert rental_egress.missing_rules(between, bridges) == ["docker0"]
    # a rule that only logs or counts lets nothing past the drops after it (stand check 2544-09 at ffee9f6)
    for logged in ("-j LOG", "-j NFLOG", '-j LOG --log-prefix "egress "', "-i docker0"):
        assert rental_egress.missing_rules(f"-A {CHAINS[0]} {logged}\n" + full, bridges) == []


_LINK_LOCAL = ipaddress.ip_network(rental_egress.LINK_LOCAL_CIDR)


def _build_dns_rules(dns_server: str) -> list[str]:
    """The DNS rules a custom build inserts ahead of our jump, as its own egress script writes them."""
    from services.docker_service import DockerService

    script = DockerService._egress_filter_script("192.0.2.5", [], True, [dns_server])
    return [part.split("-I DOCKER-USER ", 1)[1] for part in script.split("; ") if "--dport 53" in part]


@pytest.mark.parametrize(
    ("case", "missing"),
    [
        ("build_dns", []),  # a custom build's DNS rule to a link-local resolver: DNS only, which the drops let through
        ("outside_link_local", []),  # nowhere near link-local
        ("link_local_http", ["br-0123456789ab"]),
        ("any_but_dns", ["br-0123456789ab"]),
        ("not_a_private_range", ["br-0123456789ab"]),
    ],
)
def test_a_rule_ahead_of_our_jump_counts_only_if_it_can_pass_what_our_drops_drop(case, missing):
    dns, metadata = _LINK_LOCAL[1], _LINK_LOCAL[2]
    ahead = {
        "build_dns": _build_dns_rules(str(dns)),
        "outside_link_local": ["-s 192.0.2.5/32 -d 192.0.2.80/32 -p tcp -m tcp --dport 443 -j ACCEPT"],
        "link_local_http": [f"-s 192.0.2.5/32 -d {metadata}/32 -p tcp -m tcp --dport 80 -j ACCEPT"],
        "any_but_dns": ["-p udp -m udp ! --dport 53 -j ACCEPT"],
        "not_a_private_range": ["! -d 192.0.2.0/24 -j ACCEPT"],
    }[case]
    assert ahead and all(rule.endswith(" -j ACCEPT") for rule in ahead)
    read = (
        "-N DOCKER-USER\n"
        + "".join(f"-A DOCKER-USER {rule}\n" for rule in ahead)
        + f"-A DOCKER-USER -j {CHAINS[0]}\n{rental_egress._CHAIN_MARK}\n"
        + _listed(CHAINS[0], "br-0123456789ab")
    )
    assert rental_egress.missing_rules(read, ["br-0123456789ab"]) == missing


def test_the_read_script_sees_exactly_what_the_apply_script_writes(tmp_path):
    """The two scripts share one source: whatever the apply leaves in force, the read reports as present; a
    DOCKER-USER rule ahead of our jump that lets traffic through takes it out of force until the next apply."""
    env, state = _stub_host(tmp_path)
    bridges = ["br-0123456789ab", "docker0"]

    def read() -> list[str]:
        done = subprocess.run(["sh", "-c", rental_egress.link_local_read_script()], env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return rental_egress.missing_rules(done.stdout, bridges)

    def apply():
        subprocess.run(["sh", "-c", link_local_drop_script(*bridges[:1], bridges[1:])], env=env, check=True)

    assert read() == bridges  # nothing applied yet
    for _ in range(2):  # the first apply and a swap to the other chain
        apply()
        assert read() == []
    # a rule matching only another in-interface leaves every bridge protected; one on a bridge's own leaves it open
    for ahead, missing in (
        ("ACCEPT", bridges),
        ("DROP", []),
        ("ACCEPT -i eth9", []),
        ("ACCEPT -i docker+", ["docker0"]),
        ("ACCEPT ! -i eth9", bridges),
    ):
        (state / "DOCKER-USER").write_text(f"{ahead}\n" + (state / "DOCKER-USER").read_text())
        assert read() == missing
        apply()  # our jump goes back on top
        assert read() == []
    subprocess.run(["sh", "-c", link_local_cleanup_script()], env=env, check=True)
    assert read() == bridges


def _stub_host(tmp_path, extra: str = ""):
    """The iptables stub with `-S <chain>` listing that chain; ``extra`` runs first in the stub (a delay, a fault)."""
    bin_dir, state = tmp_path / "bin", tmp_path / "state"
    bin_dir.mkdir()
    state.mkdir()
    stub = _IPTABLES_STUB.replace(
        '  -S) echo "-N DOCKER-USER";',
        '  -S) [ "$chain" != DOCKER-USER ] && { echo "-N $chain"; sed "s/^/-A $chain /" "$STATE/$chain"; exit 0; }; '
        'echo "-N DOCKER-USER";',
    ).replace('chain=$2\n', f"chain=$2\n{extra}\n", 1)
    for name in ("iptables-nft", "iptables-legacy"):
        (bin_dir / name).write_text(stub)
        (bin_dir / name).chmod(0o755)
    (state / "DOCKER-USER").write_text("RETURN\n")
    return {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "STATE": str(state)}, state


def _local_runner(env):
    """Runs the helper commands here, with iptables resolved on PATH (the stub) instead of in the host root."""

    async def run(command: str):
        command = command.replace(f"HOST_NS={shlex.quote(rental_egress.HOST_NS)}", "HOST_NS=")
        proc = await asyncio.create_subprocess_exec(
            "sh", "-c", command, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        out, err = await proc.communicate()
        return SimpleNamespace(exit_status=proc.returncode, stdout=out.decode(), stderr=err.decode())

    return run


@pytest.mark.asyncio
async def test_a_read_during_a_chain_swap_never_reports_rules_that_stayed_in_force_as_missing(tmp_path, monkeypatch):
    # stand check: a read that picked the chain in force, then listed it after the swap flushed it, saw only its
    # header; reads take the host lock every swap holds, so one never lands between the swap's steps
    monkeypatch.setattr(rental_egress, "HOST_LOCK", str(tmp_path / "lock" / "apply.lock"))
    # the read's listing of our chain is slow, so the swap starts while the read is between its two calls
    env, _ = _stub_host(tmp_path, '[ "$1" = -S ] && [ "$2" != DOCKER-USER ] && sleep 0.5')
    bridges = ["br-0123456789ab", "docker0"]
    run = _local_runner(env)
    swap = helper_command(link_local_drop_script(*bridges[:1], bridges[1:]))
    assert (await run(swap)).exit_status == 0  # the first chain in force

    for _ in range(2):  # both swap directions
        read = asyncio.create_task(rental_egress.verify_rules(run, bridges=bridges))
        await asyncio.sleep(0.2)
        swapped = await run(swap)
        found, error = await read
        assert swapped.exit_status == 0 and error is None
        assert found["missing"] == []


@pytest.mark.asyncio
async def test_an_idle_capable_executor_without_its_rules_is_hidden_by_the_runs_own_events(context_factory, monkeypatch):
    """The idle read is a step of the run, not a completion step, so its error is one the backend hides the node for;
    the completion instance leaves the host alone."""
    from unittest.mock import AsyncMock

    from services.task.availability import run_availability_errors
    from services.task.pipeline import Pipeline

    _capable(monkeypatch)
    ssh = _ssh(helper_stdout="")
    last_run: dict = {}
    checks = [RentalEgressGuardCheck(on_completion=False, last_run=last_run), RentalEgressGuardCheck(last_run=last_run)]

    ok, events, _ = await Pipeline(checks, AsyncMock()).run(context_factory(ssh=ssh))

    assert ok is True
    assert [e.reason_code for e in events] == ["RENTAL_EGRESS_RULES_MISSING"]
    assert [e["reason_code"] for e in run_availability_errors(ok, events)] == ["RENTAL_EGRESS_RULES_MISSING"]
    assert len(_helper_calls(ssh)) == 1 and _read_only(ssh)


@pytest.mark.asyncio
async def test_a_run_ended_early_by_a_fatal_check_still_sends_a_confirmed_miss(context_factory, monkeypatch):
    # stand check: the in-run read never runs when a fatal check ends the run first, and its empty error list would
    # list the node again; the completion step carries the held miss into the run's errors, the verdict unchanged
    from unittest.mock import AsyncMock

    from services.task.availability import run_availability_errors
    from services.task.messages import GpuCountMessages
    from services.task.pipeline import CheckResult, Pipeline

    class _Fatal:
        check_id = "gpu.count"
        fatal = True

        async def run(self, ctx):
            return CheckResult(
                passed=False,
                event=rental_egress_guard.render_message(
                    GpuCountMessages.COUNT_EXCEEDS, ctx=ctx, check_id=self.check_id, what={}
                ),
            )

    _capable(monkeypatch)
    ssh = _ssh(helper_stdout="")
    state = {"last_run": {}, "missing": {}}
    in_run, at_completion = RentalEgressGuardCheck(on_completion=False, **state), RentalEgressGuardCheck(**state)

    ok, events, _ = await Pipeline([_RootLogin(), in_run, at_completion], AsyncMock()).run(context_factory(ssh=ssh))
    assert ok is True and state["missing"]  # confirmed missing

    ok, events, _ = await Pipeline([_RootLogin(), _Fatal(), in_run, at_completion], AsyncMock()).run(
        context_factory(ssh=ssh)
    )
    assert ok is False and events[-1].reason_code == "GPU_COUNT_EXCEEDS_MAX"  # still the verdict
    assert [e["reason_code"] for e in run_availability_errors(ok, events)] == ["RENTAL_EGRESS_RULES_MISSING"]


@pytest.mark.parametrize(
    ("template_name", "published"),
    [
        # hidden at once: its own VERIFICATION_FAILED entry, not replaced by the held miss
        ("GpuFingerprintMessages.UUID_CHANGED", ["VERIFICATION_FAILED"]),
        # keeps the stored list (None), which the held miss would have replaced
        ("GpuLossHoldMessages.POD_UNREAD", None),
    ],
)
@pytest.mark.asyncio
async def test_a_held_miss_leaves_a_run_whose_own_end_decides_its_publication(
    context_factory, monkeypatch, template_name, published
):
    # stand check 2544-11
    from unittest.mock import AsyncMock

    from services.task import messages
    from services.task.availability import run_availability_errors
    from services.task.pipeline import CheckResult, Pipeline

    holder, attr = template_name.split(".")
    template = getattr(getattr(messages, holder), attr)

    class _Fatal:
        check_id = "gpu.fault"
        fatal = True

        async def run(self, ctx):
            return CheckResult(
                passed=False,
                event=rental_egress_guard.render_message(template, ctx=ctx, check_id=self.check_id, what={}),
            )

    _capable(monkeypatch)
    ssh = _ssh(helper_stdout="")
    state = {"last_run": {}, "missing": {}}
    in_run, at_completion = RentalEgressGuardCheck(on_completion=False, **state), RentalEgressGuardCheck(**state)

    ok, events, _ = await Pipeline([_RootLogin(), in_run, at_completion], AsyncMock()).run(context_factory(ssh=ssh))
    assert ok is True and state["missing"]  # confirmed missing

    ok, events, _ = await Pipeline([_RootLogin(), _Fatal(), in_run, at_completion], AsyncMock()).run(
        context_factory(ssh=ssh)
    )
    assert ok is False and events[-1].reason_code == template.reason
    errors = run_availability_errors(ok, events)
    assert (None if errors is None else [e["reason_code"] for e in errors]) == published


def _executor(events, capable):
    """The executor's /version and its signed apply endpoint, as the create sees them."""

    class Client:
        def __init__(self, keypair, **kwargs):
            pass

        async def advertised(self, executor_info):
            return SimpleNamespace(capabilities={rental_egress.RENTAL_EGRESS_CAPABILITY} if capable else set())

        async def apply_rental_egress(self, executor_info, miner_hotkey):
            events.append(("apply", miner_hotkey))
            return True

    return Client


class _Network:
    def __init__(self, events):
        self.events = events

    async def ensure_rental_network(self, name):
        self.events.append(("network", name))
        return "br-0123456789ab"


def _reads(events, answer):
    """The read's own SSH connection: True present, False missing, None unreadable, "stalled" a command that never
    answers, "unopened" a dial that never answers."""

    class Connection:
        async def run(self, command):
            events.append(("read", rental_egress.HOST_LOCK in command))
            if answer == "stalled":
                await asyncio.Event().wait()
            if answer is None:
                return SimpleNamespace(exit_status=4, stdout="", stderr="DOCKER-USER not readable")
            listed = f"-N {CHAINS[0]}\n" + (_listed(CHAINS[0], "br-0123456789ab") if answer else "")
            return SimpleNamespace(exit_status=0, stdout=listed, stderr="")

        def abort(self):
            events.append(("aborted", True))

    @contextlib.asynccontextmanager
    async def connect():
        if answer == "unopened":
            await asyncio.Event().wait()
        yield Connection()

    return connect


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("capable", "answer", "refused", "expected"),
    [
        (True, True, False, ["network", "apply", "read"]),
        (True, False, True, ["network", "apply", "read"]),  # confirmed missing after the write: never created
        (True, None, False, ["network", "apply", "read"]),  # unreadable: fail-open, as the guard
        (True, "stalled", False, ["network", "apply", "read", "aborted"]),  # bounded, its connection aborted
        (True, "unopened", False, ["network", "apply"]),  # a dial that never answers: bounded, proceeds
        (False, False, False, []),  # an older executor: the guard writes them, as before, with no wait
    ],
    ids=["written-then-present", "still-missing", "unreadable", "stalled-read", "unopened-channel", "older-executor"],
)
async def test_a_rental_container_never_starts_before_a_capable_executor_has_written_its_rules(
    monkeypatch, capable, answer, refused, expected
):
    # PR review: the create makes the network, so it has the executor write the rules on it (synchronously, the
    # executor the only writer) and reads its bridge back before the container exists; the read has a deadline
    from services import docker_service
    from services.rental_docker_sdk import ContainerCreateRefused

    events = []
    monkeypatch.setattr(docker_service, "LocalVerifyClient", _executor(events, capable))
    monkeypatch.setattr(docker_service, "HELPER_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(docker_service, "_OWN_SSH_CONNECTION_MARGIN_SEC", 0)
    call = docker_service.require_rental_egress_rules(
        _Network(events), _reads(events, answer), SimpleNamespace(), None, "miner-hk", "lium-rentals"
    )
    if refused:
        with pytest.raises(ContainerCreateRefused):
            await asyncio.wait_for(call, 5)
    else:
        await asyncio.wait_for(call, 5)
    assert [e[0] for e in events] == expected
    if capable:
        assert events[:2] == [("network", "lium-rentals"), ("apply", "miner-hk")]
    if "read" in [e[0] for e in events]:
        assert events[2] == ("read", True)  # read under the host lock


@pytest.mark.asyncio
async def test_a_capable_executor_whose_version_is_briefly_unreadable_still_has_its_rules_read(monkeypatch):
    # stand check: a /version that cannot be read at the moment never skips the read-back of an executor last seen
    # applying the rules; a readable answer without the capability (a downgrade) puts it back on the older path
    from services import docker_service, local_verify_client
    from services.local_verify_client import Advertised
    from services.rental_docker_sdk import ContainerCreateRefused

    monkeypatch.setattr(local_verify_client, "_APPLIES_RENTAL_EGRESS", set())
    monkeypatch.setattr(docker_service, "HELPER_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(docker_service, "_OWN_SSH_CONNECTION_MARGIN_SEC", 0)
    executor = SimpleNamespace(uuid="e1", address="203.0.113.7", port=8080)
    answers = iter([
        Advertised({rental_egress.RENTAL_EGRESS_CAPABILITY}, None, answered=True),
        Advertised(set(), None),  # unreadable at the moment
        Advertised(set(), None, answered=True),  # answered without it
    ])
    events = []

    class Client(_executor(events, True)):
        async def advertised(self, executor_info):
            return next(answers)

    monkeypatch.setattr(docker_service, "LocalVerifyClient", Client)

    async def create():
        await docker_service.require_rental_egress_rules(
            _Network(events), _reads(events, False), executor, None, "miner-hk", "lium-rentals"
        )

    for _ in range(2):  # seen capable, then unreadable: both read back missing and refused
        with pytest.raises(ContainerCreateRefused):
            await asyncio.wait_for(create(), 5)
    assert [e[0] for e in events] == ["network", "apply", "read"] * 2
    events.clear()
    await asyncio.wait_for(create(), 5)  # the downgrade: the guard writes them over SSH, as for any older executor
    assert events == []
