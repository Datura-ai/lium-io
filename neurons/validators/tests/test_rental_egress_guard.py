"""Running rental containers get the link-local egress drop that builds already have."""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import os
import shlex
import subprocess
from types import SimpleNamespace

import asyncssh
import pytest
from datura import rental_egress
from datura.rental_egress import (
    CHAINS,
    LINK_LOCAL_CIDR,
    METADATA_CIDRS,
    helper_command,
    legacy_bridge_inventory,
    legacy_network_ids,
    link_local_cleanup_script,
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

pytestmark = pytest.mark.real_first_rules_read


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


def _helper_calls(ssh) -> list[str]:
    """The apply or cleanup helper runs, without the generation reads before each inventory."""
    return [c for c in ssh.calls if "nsenter -t 1 " in c and not _is_generation_read(c)]


def _drops(bridge: str) -> list[str]:
    """The rules the apply writes for ``bridge``: tcp and udp to every metadata range, DNS left open."""
    return [f"-i {bridge} -d {cidr} -p {p} ! --dport 53 -j DROP" for cidr in METADATA_CIDRS for p in ("tcp", "udp")]


def _in_helper(command: str, helper: str) -> bool:
    """``command`` as a helper run holds it: once, single-quoted in its INNER variable."""
    return command.removeprefix("exec ").replace("'", "'\"'\"'") in helper


def test_script_rebuilds_the_rules_in_a_fresh_chain_and_swaps_it_in():
    full = link_local_drop_script("br-0123456789ab", ["docker0"])
    script = full[: full.index("if [ ! -d ")]  # the rules; the boot copy after them is the same text again
    assert "for BR in br-0123456789ab docker0; do" in script
    for rule in _drops("$BR"):
        for chain in ("$NEW", "$FNEW"):
            assert f"$IPT -A {chain} {rule}" in script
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
    # only the metadata ranges are dropped (Azure's wire server and Alibaba's metadata besides link-local, each
    # with DNS open as link-local is): private ranges stay reachable
    assert set(METADATA_CIDRS) == {LINK_LOCAL_CIDR, "168.63.129.16/32", "100.100.100.200/32"}
    assert script.count(" -d ") == 12 and all(script.count(f"-d {c} ") == 4 for c in METADATA_CIDRS)
    assert "-A $FNEW" not in script.replace("-A $FNEW -i ", "")


def test_an_ended_legacy_pod_or_a_recreated_network_leaves_no_rule():
    before = link_local_drop_script("br-aaaaaaaaaaaa", ["docker0"])
    after = link_local_drop_script("br-bbbbbbbbbbbb", [])
    assert "br-aaaaaaaaaaaa" not in after and "docker0" not in after
    assert "for BR in br-aaaaaaaaaaaa docker0;" in before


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
    root = f"HOST_NS={shlex.quote(rental_egress_guard.HOST_NS)} " + helper_command(link_local_drop_script("br-0123456789ab", [], counted=[]), "0")
    assert helper.startswith(f"INNER={shlex.quote(root)}; if ! {{ [ \"$(id -u)\" = 0 ] && {{ [ \"$(readlink /proc/1/ns/mnt)\" ")
    assert helper.endswith('; fi; eval "$INNER"')
    assert "then /usr/bin/docker run --rm --privileged --pid=host " in helper
    # no container on a root executor: a registry refusing an anonymous pull (Docker Hub's rate limit) never matters
    assert not any("docker run" in call or "docker pull" in call for call in ssh.calls if call != helper and not _is_generation_read(call))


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
    assert _in_helper(helper_command(link_local_cleanup_script(), "0"), helper)
    script = link_local_cleanup_script()
    for chain in CHAINS:
        assert f"for C in DOCKER-USER FORWARD; do while $IPT -D $C -j {chain}" in script and f"$IPT -F {chain}" in script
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
    # enough for the stored-miss read and the pre-check, then 0.2 s of budget for the remote calls
    enough = rental_egress_guard.HELPER_TIMEOUT_SECONDS + margin
    left = iter([enough, enough, margin + 0.2])
    monkeypatch.setattr(rental_egress_guard, "task_seconds_left", lambda ctx: next(left))

    stalls = []

    async def stalled(*a, **k):
        stalls.append(True)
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
    assert ok is True and finalized == [True] and stalls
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
    assert _in_helper(helper_command(link_local_drop_script("br-0123456789ab", [], counted=[]), "0"), helper)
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
    assert _in_helper(helper_command(link_local_drop_script(None, ["docker0"], counted=[]), "0"), helper)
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
    assert _in_helper(helper_command(link_local_drop_script("br-0123456789ab", [], counted=[]), "0"), apply_cmd)
    assert _in_helper(helper_command(link_local_cleanup_script(), "0"), cleanup_cmd)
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

    expected = helper_command(link_local_drop_script("br-0123456789ab" if network_present else None, ["docker0"], counted=[]), "0")
    assert [_in_helper(expected, helper) for helper in _helper_calls(ssh)] == [True, True]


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
        assert _in_helper(helper_command(link_local_cleanup_script(), "0"), helper)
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
[ "$op" = -S ] && [ -z "$chain" ] && { echo "iptables: table \`filter' is incompatible, use 'nft' tool." >&2; exit 1; }
[ "$op $chain" = "-S FORWARD" ] && { echo "-N FORWARD"; sed -e '/^-/s/^/-A FORWARD /' -e '/^-A/!s/^/-A FORWARD -j /' "$STATE/FORWARD" 2>/dev/null; exit 0; }
case "$op" in
  -L) [ -f "$STATE/$chain" ] || { echo "iptables: No chain/target/match by that name." >&2; exit 1; } ;;
  -S) echo "-N DOCKER-USER"; grep -v RETURN "$STATE/DOCKER-USER" | sed 's/^/-A DOCKER-USER -j /' ;;
  -C) grep -qx "$4" "$STATE/$chain" 2>/dev/null || { shift 2; grep -qxF -- "$*" "$STATE/$chain" 2>/dev/null; } || exit 1 ;;  # 1 is "no such rule", as iptables answers
  -D) grep -qx "$4" "$STATE/$chain" || exit 1
      awk -v c="$4" '$0 == c && !d { d = 1; next } 1' "$STATE/$chain" > "$STATE/t"; mv "$STATE/t" "$STATE/$chain" ;;
  -N) [ -f "$STATE/$chain" ] && exit 1; : > "$STATE/$chain" ;;
  -F) { grep -qx "$chain" "$STATE/DOCKER-USER" || grep -qx "$chain" "$STATE/FORWARD" 2>/dev/null; } && [ -s "$STATE/$chain" ] && touch "$STATE/FLUSHED_ACTIVE"
      [ -f "$STATE/$chain" ] && : > "$STATE/$chain" ;;
  -A) shift 2; echo "$*" >> "$STATE/$chain" ;;
  -I) case "$3" in [0-9]*) cat "$STATE/$chain" 2>/dev/null | awk -v n="$3" -v r="$5" 'NR == n { print r } { print } END { if (NR < n) print r }' > "$STATE/t" ;;
      *) { echo "$4"; cat "$STATE/$chain" 2>/dev/null; } > "$STATE/t" ;; esac; mv "$STATE/t" "$STATE/$chain" ;;
  -X) [ -s "$STATE/$chain" ] && exit 1
      # as iptables does ("Too many links"): a chain another chain still jumps to is not deleted
      for f in "$STATE"/*; do [ "$f" != "$STATE/$chain" ] && grep -qxE "(.*-[jg] )?$chain" "$f" && exit 1; done
      rm "$STATE/$chain" ;;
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
        assert rules == _drops("br-0123456789ab")


def _jumps_and_rules(state) -> list[tuple[str, list[str]]]:
    jumps = [j for j in (state / "DOCKER-USER").read_text().split() if j in CHAINS]
    return [(j, (state / j).read_text().splitlines()) for j in jumps]


@pytest.mark.parametrize("die_after", range(1, 19))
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
    old_rules = _drops("br-aaaaaaaaaaaa")
    new_rules = _drops("br-bbbbbbbbbbbb")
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
@pytest.mark.parametrize("die_after", range(1, 20))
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
    rules = _drops("br-bbbbbbbbbbbb")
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
if [ "$1" = "${SLOW:-}" ]; then
  exec 8>>"$STATE/lifetime" && flock -s 8 || exit 1
  echo $$ > "$STATE/started"
  sleep 3
  touch "$STATE/done"
fi
case "$1" in -C|-D) exit 1 ;; esac
exit 0
"""


def _probe(tmp_path, monkeypatch, slow=""):
    bin_dir, state = tmp_path / "bin", tmp_path / "state"
    bin_dir.mkdir()
    state.mkdir()
    for name in ("iptables-nft", "iptables-legacy", "iptables-nft-restore", "iptables-legacy-restore"):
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

    state, lock, env = _probe(tmp_path, monkeypatch, slow="-I")
    monkeypatch.setattr(rental_egress, "HELPER_RUN_SECONDS", 1)
    command = helper_command(link_local_drop_script("br-0123456789ab", []))
    if kills == "shell-only":
        command = command.replace("timeout -s KILL", "timeout --foreground -s KILL", 1)

    # The probe opens its own shared lock in case the helper closes inherited descriptors.
    command = 'exec 8>>"$STATE/lifetime" && flock -s 8 || exit 1; ' + command
    # no pipes: an orphaned call holding them would make run() wait for it
    done = subprocess.run(["sh", "-c", command], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert done.returncode != 0 and (state / "started").exists()

    subprocess.run(["flock", "-w", "6", lock, "true"], check=True)
    finished_when_freed = (state / "done").exists()
    calls_when_freed = (state / "log").read_text()
    subprocess.run(["flock", "-w", "3.5", state / "lifetime", "true"], check=True)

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
    root_id = '#!/bin/sh\n[ "$1" = -u ] && echo 0 || echo root\n'  # the executor container runs as root
    for name, body in (
        ("iptables-nft", _IPTABLES_STUB),
        ("iptables-legacy", _IPTABLES_STUB),
        ("nsenter", _HOST_NSENTER_STUB),
        ("id", root_id),
    ):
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
        assert rules == _drops("br-0123456789ab")


# DAH-6855: an executor that applies the rules itself; the validator only reads them back.


# 7 Dec 2026: on prod the read hid about 5% of the nodes on executor 1.212, so a missed read now falls back to the
# validator's own apply. These hold the fail-closed read and come back with it.
_FAIL_CLOSED_READ_OFF = pytest.mark.skip(reason="a missed read falls back to the validator's apply")


def _capable(monkeypatch, capabilities=(rental_egress.RENTAL_EGRESS_CAPABILITY,)):
    async def advertised(ctx):
        return set(capabilities)

    monkeypatch.setattr(rental_egress_guard, "advertised_capabilities", advertised)


# `iptables -S <chain>` as the host prints it: options in its own order, with the -m module the rule loads.
def _listed(chain, bridge, cidrs=METADATA_CIDRS):
    return "".join(
        f"-A {chain} -d {c} -i {bridge} -p {p} -m {p} ! --dport 53 -j DROP\n" for c in cidrs for p in ("tcp", "udp")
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
    [read, boot] = _helper_calls(ssh)
    assert _read_only(ssh) and rental_egress.HOST_LOCK in read and "boot restore not installed" in boot
    assert check._last_run  # read once per interval while they are in place


@pytest.mark.asyncio
async def test_an_executor_listing_only_the_first_capability_is_applied_to_not_read(context_factory, monkeypatch):
    # its own helper drops link-local alone, so the validator writes the full set rather than trusting its read
    _capable(monkeypatch, (rental_egress.RENTAL_EGRESS_CAPABILITY_V1,))
    ssh = _ssh()
    result = await RentalEgressGuardCheck(on_completion=False).run(context_factory(ssh=ssh))
    assert result.event.reason_code == "RENTAL_EGRESS_GUARD_APPLIED" and not _read_only(ssh)


@_FAIL_CLOSED_READ_OFF
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("boot_line", "reason_code"),
    [
        # PR review: live rules in place, boot copy not installable: every create's read-back refuses, so it is hidden
        ("boot restore not installed: docker.service drop-in not loaded", "RENTAL_EGRESS_RULES_MISSING"),
        # no systemd docker.service: nothing to install the boot copy into, as the pre-start read-back
        (rental_egress.NO_BOOT_UNIT, "RENTAL_EGRESS_GUARD_PRESENT"),
    ],
)
async def test_a_capable_executor_without_its_boot_copy_is_hidden_as_its_creates_are_refused(
    context_factory, monkeypatch, boot_line, reason_code
):
    _capable(monkeypatch)
    ssh = _ssh(helper_stdout=f"-N {CHAINS[0]}\n" + _listed(CHAINS[0], "br-0123456789ab") + f"{boot_line}\n")

    result = await RentalEgressGuardCheck(on_completion=False).run(context_factory(ssh=ssh))

    assert result.event.reason_code == reason_code and _read_only(ssh)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("taken", "helper_calls"),
    # the read that missed, the validator's apply, then its read-back: clean (rules, boot copy) or missing again
    [(True, 4), (False, 3)],
    ids=["read-back-clean", "apply-exits-zero-but-still-missing"],
)
async def test_rules_read_back_missing_on_a_capable_executor_are_applied_by_the_validator_and_read_back(
    context_factory, monkeypatch, taken, helper_calls
):
    from services.task.availability import availability_errors

    _capable(monkeypatch)
    present = f"-N {CHAINS[0]}\n" + _listed(CHAINS[0], "br-0123456789ab")
    ssh = _ssh(helper_stdout=["", "", present] if taken else "")
    check = RentalEgressGuardCheck(on_completion=False)

    result = await check.run(context_factory(ssh=ssh))

    errors = availability_errors([result.event])
    if taken:
        assert result.event.reason_code == "RENTAL_EGRESS_GUARD_PRESENT" and errors == [] and check._missing == {}
    else:
        assert [e.reason_code for e in errors] == ["RENTAL_EGRESS_RULES_MISSING"] and check._missing  # held
    assert len(_helper_calls(ssh)) == helper_calls


@_FAIL_CLOSED_READ_OFF
@pytest.mark.asyncio
async def test_a_rules_listing_that_shows_them_missing_stands_when_the_boot_copy_read_after_it_fails(
    context_factory, monkeypatch
):
    # stand 2544-37 at 2d32b30: the listing reads fine and shows no rules; the boot read then fails
    _capable(monkeypatch)
    ssh = _ssh(helper_rc=[0, 4], helper_stdout="")

    result = await RentalEgressGuardCheck(on_completion=False).run(context_factory(ssh=ssh))

    assert result.event.reason_code == "RENTAL_EGRESS_RULES_MISSING"
    assert len(_helper_calls(ssh)) == 1  # the boot read is not even run on a miss


@_FAIL_CLOSED_READ_OFF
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
    assert check._missing  # the in-run read comes back next cycle, so the error stands only while they are missing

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
async def test_a_confirmed_miss_outlives_a_validator_restart_until_a_read_finds_the_rules(context_factory, monkeypatch):
    # a restarted validator's first cycles that read nothing must not send an empty list: the backend would clear the
    # stored miss and list the node again with its rules still missing
    from helpers import build_services

    services = build_services()
    await _seed_held_miss(context_factory, monkeypatch, services)

    restarted = RentalEgressGuardCheck(rented_only=True)  # the process's memory is gone, Redis is not
    unread = await restarted.run(context_factory(ssh=_ssh(helper_rc=4), services=services))
    present = f"-N {CHAINS[0]}\n" + _listed(CHAINS[0], "br-0123456789ab")
    recovered = await restarted.run(context_factory(ssh=_ssh(helper_stdout=present), services=services))
    after_clear = RentalEgressGuardCheck(rented_only=True)
    unread_again = await after_clear.run(context_factory(ssh=_ssh(helper_rc=4), services=services))

    assert [_reported(r) for r in (unread, recovered, unread_again)] == [_missing_codes(), [], []]


@pytest.mark.asyncio
async def test_a_restarted_validators_first_check_near_its_deadline_still_reports_the_stored_miss(
    context_factory, monkeypatch
):
    # stand check: with 20 s left the store read got a zero timeout and raised on a fresh connection. The read gets at
    # least 1 s, so the first check reports the stored miss rather than a list without it the backend would clear
    from helpers import FakeRedis, build_services

    class FreshConnection(FakeRedis):
        gets = 0

        async def get(self, key):
            self.gets += 1
            await asyncio.sleep(0.01)  # a new connection's round trip: never inside a zero timeout
            return await super().get(key)

    redis_ = FreshConnection()
    services = build_services(redis=redis_)
    await _seed_held_miss(context_factory, monkeypatch, services)
    redis_.gets = 0

    restarted = RentalEgressGuardCheck(rented_only=True)
    monkeypatch.setattr(rental_egress_guard, "task_seconds_left", lambda ctx: 20)
    near_deadline = await restarted.run(context_factory(ssh=_ssh(helper_rc=4), services=services))
    assert _reported(near_deadline) == _missing_codes() and redis_.gets == 1

def _rented(monkeypatch):
    monkeypatch.setattr(
        rental_egress_guard,
        "rental_of_this_node",
        lambda ctx: SimpleNamespace(pods=[SimpleNamespace(docker_container_name="pod")]),
    )


def _reported(result):
    from services.task.availability import availability_errors

    return [e.reason_code for e in availability_errors([result.event])]


def _missing_codes():
    from services.task.availability import AvailabilityErrorCode

    return [AvailabilityErrorCode.RENTAL_EGRESS_RULES_MISSING]


async def _seed_held_miss(context_factory, monkeypatch, services):
    # a confirmed miss stored in Redis: the read finds our rules missing and the validator's repair after it fails
    _capable(monkeypatch)
    _rented(monkeypatch)
    listed = f"-N {CHAINS[0]}\n" + _listed(CHAINS[0], "br-other")
    check = RentalEgressGuardCheck(rented_only=True)
    result = await check.run(context_factory(ssh=_ssh(helper_rc=[0, 4], helper_stdout=listed), services=services))
    assert _reported(result) == _missing_codes()
    return check


@pytest.mark.asyncio
async def test_a_held_miss_checked_for_weeks_of_unread_and_unwritten_checks_outlives_a_restart(context_factory, monkeypatch):
    # gateway review: a confirmed miss, then weeks of checks that read nothing and whose writes fail, then a restart:
    # still held, as the stored miss has no expiry for those checks to keep renewing
    import redis.exceptions

    from helpers import FakeRedis, build_services

    class ExpiringRedis(FakeRedis):
        now = 0.0
        writes_fail = False

        async def set(self, key, value, ex=None):
            if self.writes_fail:
                raise redis.exceptions.ConnectionError("pool timeout")
            await super().set(key, value, ex=ex)
            if ex is not None:
                self.ttl[key] = self.now + ex

        async def get(self, key):
            if self.ttl.get(key) is not None and self.now >= self.ttl[key]:
                self.store.pop(key, None)
            return await super().get(key)

    redis_ = ExpiringRedis()
    services = build_services(redis=redis_)
    check = await _seed_held_miss(context_factory, monkeypatch, services)
    redis_.writes_fail = True
    for day in range(1, 31):
        redis_.now = day * 24 * 3600
        unread = await check.run(context_factory(ssh=_ssh(helper_rc=4), services=services))
        assert _reported(unread) == _missing_codes()

    restarted = RentalEgressGuardCheck(rented_only=True)
    after = await restarted.run(context_factory(ssh=_ssh(helper_rc=4), services=services))

    assert _reported(after) == _missing_codes()


@pytest.mark.asyncio
async def test_an_apply_that_leaves_the_boot_copy_not_installed_never_clears_a_held_miss(context_factory, monkeypatch):
    # a restarted validator that cannot read /version takes the apply path; its apply writes the live rules but not
    # the boot copy, which every create's read-back refuses: the stored miss stands
    from helpers import build_services

    services = build_services()
    await _seed_held_miss(context_factory, monkeypatch, services)
    [stored] = list(services.redis.store)

    _capable(monkeypatch, capabilities=())
    restarted = RentalEgressGuardCheck(rented_only=True)
    not_installed = "boot restore not installed: drop-in not written\n"
    result = await restarted.run(context_factory(ssh=_ssh(helper_stdout=not_installed), services=services))

    assert _reported(result) == _missing_codes()
    assert stored in services.redis.store


@pytest.mark.asyncio
@pytest.mark.parametrize("repair", ["fails", "raises"])
async def test_a_read_miss_whose_validator_repair_fails_is_held(context_factory, monkeypatch, repair):
    _capable(monkeypatch)
    check = RentalEgressGuardCheck(on_completion=False)
    if repair == "raises":

        async def apply_raises(run, *args, **kwargs):
            raise OSError("ssh dropped")

        monkeypatch.setattr(rental_egress_guard, "apply_rules", apply_raises)
    # the read finds no rules (exit 0, empty listing); the validator's apply after it fails
    ssh = _ssh(helper_rc=[0, 4], helper_stdout="")

    result = await check.run(context_factory(ssh=ssh))

    assert _reported(result) == _missing_codes() and check._missing


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["error", "stall"])
@pytest.mark.parametrize("position", ["in_run", "completion"])
async def test_an_unread_held_miss_store_never_sends_a_list_without_it(context_factory, monkeypatch, failure, position):
    # after a restart the stored miss may be there: a Redis read that fails or stalls ends the run as the
    # validator's own Redis failure (the cycle is withheld), inside the guard's budget; at completion too, for a run
    # that ended before the in-run read
    from unittest.mock import AsyncMock

    import redis.exceptions

    from helpers import FakeRedis, build_services
    from services.task.messages import GpuCountMessages
    from services.task.pipeline import CheckResult, Pipeline

    class Unread(FakeRedis):
        async def get(self, key):
            if failure == "stall":
                await asyncio.Event().wait()
            raise redis.exceptions.ConnectionError("pool timeout")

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
    _rented(monkeypatch)
    monkeypatch.setattr(rental_egress_guard, "_REDIS_READ_TIMEOUT_SECONDS", 0.05)
    ctx = context_factory(ssh=_ssh(helper_rc=4), services=build_services(redis=Unread()))
    if position == "in_run":
        run = RentalEgressGuardCheck(rented_only=True).run(ctx)
    else:
        run = Pipeline([_RootLogin(), _Fatal(), RentalEgressGuardCheck()], AsyncMock()).run(ctx)

    with pytest.raises((redis.exceptions.ConnectionError, redis.exceptions.TimeoutError)):
        await asyncio.wait_for(run, timeout=2)


@pytest.mark.asyncio
async def test_a_held_miss_read_queued_on_a_busy_pool_does_not_end_the_run(context_factory, monkeypatch):
    # a wave's burst waits in the pool for a connection longer than a write is given; the read waits with it
    from helpers import FakeRedis, build_services

    class BusyPool(FakeRedis):
        async def get(self, key):
            await asyncio.sleep(1.2)
            return await super().get(key)

    _capable(monkeypatch)
    _rented(monkeypatch)
    monkeypatch.setattr(rental_egress_guard, "_REDIS_TIMEOUT_SECONDS", 0.05)
    ctx = context_factory(ssh=_ssh(helper_rc=4), services=build_services(redis=BusyPool()))

    assert _reported(await RentalEgressGuardCheck(rented_only=True).run(ctx)) == []


@pytest.mark.asyncio
async def test_the_store_is_read_on_every_check_and_an_unread_one_never_drops_a_held_miss(context_factory, monkeypatch):
    import redis.exceptions

    from helpers import FakeRedis, build_services

    class Counted(FakeRedis):
        gets = 0
        fail_next = True

        async def get(self, key):
            self.gets += 1
            if self.fail_next:
                self.fail_next = False
                raise redis.exceptions.ConnectionError("pool timeout")
            return await super().get(key)

    _capable(monkeypatch)
    _rented(monkeypatch)
    redis_ = Counted()
    services = build_services(redis=redis_)
    check = RentalEgressGuardCheck(rented_only=True)

    with pytest.raises(redis.exceptions.ConnectionError):
        await check.run(context_factory(ssh=_ssh(helper_rc=4), services=services))
    for _ in range(3):
        assert _reported(await check.run(context_factory(ssh=_ssh(helper_rc=4), services=services))) == []

    # DAH-8207: every check reads the store (a miss another process stored is seen on the node's next check)
    assert redis_.gets == 4

    # a miss held here stands when the store cannot be read
    ctx = context_factory(ssh=_ssh(helper_rc=4), services=services)
    key = (ctx.miner_hotkey, ctx.executor.uuid, ctx.executor.address, ctx.executor.ssh_port)
    check._missing[key] = {"bridge": "br-0123456789ab", "legacy_bridges": [], "missing": ["br-0123456789ab"]}
    redis_.fail_next = True
    assert _reported(await check.run(ctx)) == _missing_codes()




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


@_FAIL_CLOSED_READ_OFF
@pytest.mark.asyncio
async def test_the_completion_instance_reads_a_capable_executor_the_run_never_reached(context_factory, monkeypatch):
    # PR review 2544-30: a run that ended before the in-run guard must still be read, only read
    _capable(monkeypatch)
    ssh = _ssh()
    check = RentalEgressGuardCheck()

    result = await check.run(context_factory(ssh=ssh))

    assert result.event.reason_code != "RENTAL_EGRESS_GUARD_SKIPPED" and _read_only(ssh) and _helper_calls(ssh)
    assert check._last_run != {}

    # read once per interval at completion, a held miss too (the in-run instance re-reads that every cycle)
    again_ssh = _ssh()
    again = await check.run(context_factory(ssh=again_ssh))
    assert again.event.reason_code == result.event.reason_code and _helper_calls(again_ssh) == []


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


def test_miss_reasons_accepts_the_hosts_listing_and_nothing_weaker():
    bridges = ["br-0123456789ab", "docker0"]
    full = _listed(CHAINS[0], "br-0123456789ab") + _listed(CHAINS[0], "docker0")
    assert list(rental_egress.miss_reasons(full, bridges)) == []
    # our own append form, as the test iptables keeps it
    applied = "".join(f"-A X {rule}\n" for b in bridges for rule in _drops(b))
    assert list(rental_egress.miss_reasons(applied, bridges)) == []
    # what an older helper writes (link-local only) leaves the other metadata ranges open: missing, so it is applied
    link_local_only = "".join(_listed(CHAINS[0], b, (LINK_LOCAL_CIDR,)) for b in bridges)
    assert list(rental_egress.miss_reasons(link_local_only, bridges)) == bridges
    for cidr in METADATA_CIDRS:
        changed = full.replace(f"-d {cidr} -i docker0 -p tcp", "-d 192.0.2.9/32 -i docker0 -p tcp")
        assert list(rental_egress.miss_reasons(changed, bridges)) == ["docker0"]
    assert list(rental_egress.miss_reasons(_listed(CHAINS[0], "docker0"), bridges)) == ["br-0123456789ab"]
    udp_only = "".join(line + "\n" for line in _listed(CHAINS[0], "docker0").splitlines() if "-p udp" in line)
    assert list(rental_egress.miss_reasons(udp_only, ["docker0"])) == ["docker0"]
    narrowed = full.replace("-i docker0 -p tcp", "-i docker0 -s 192.0.2.2/32 -p tcp")
    assert list(rental_egress.miss_reasons(narrowed, bridges)) == ["docker0"]
    wider_dns = full.replace("! --dport 53", "! --dport 443", 1)
    assert list(rental_egress.miss_reasons(wider_dns, bridges)) == ["br-0123456789ab"]
    # a rule that lets traffic through ahead of a drop takes it out of force (stand check)
    for shadow in (f"-A {CHAINS[0]} -j ACCEPT\n", f"-A {CHAINS[0]} -s 192.0.2.0/24 -j RETURN\n"):
        assert list(rental_egress.miss_reasons(shadow + full, bridges)) == bridges
    between = _listed(CHAINS[0], "br-0123456789ab") + f"-A {CHAINS[0]} -j RETURN\n" + _listed(CHAINS[0], "docker0")
    assert list(rental_egress.miss_reasons(between, bridges)) == ["docker0"]
    # a rule that only logs or counts lets nothing past the drops after it (stand check 2544-09 at ffee9f6)
    for logged in ("-j LOG", "-j NFLOG", '-j LOG --log-prefix "egress "', "-i docker0"):
        assert list(rental_egress.miss_reasons(f"-A {CHAINS[0]} {logged}\n" + full, bridges)) == []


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
        ("other_metadata_http", ["br-0123456789ab"]),  # a metadata range outside link-local is dropped too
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
        "other_metadata_http": [f"-d {METADATA_CIDRS[2]} -p tcp -m tcp --dport 80 -j ACCEPT"],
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
    assert list(rental_egress.miss_reasons(read, ["br-0123456789ab"])) == missing


@pytest.mark.parametrize(
    ("jump", "provider", "missing"),
    [
        ("-j PROVIDER", ["-j LOG", "-j RETURN"], []),  # review at 0770b76: logs and comes back
        ("-j PROVIDER", ["-j ACCEPT"], ["br-0123456789ab"]),
        ("-g PROVIDER", ["-j LOG"], ["br-0123456789ab"]),  # a goto never comes back to DOCKER-USER
        ("-j UNLISTED", [], ["br-0123456789ab"]),  # a chain the listing does not show: taken as letting through
    ],
)
def test_a_jump_ahead_of_ours_into_a_host_chain_counts_by_what_that_chain_does(jump, provider, missing):
    bridge = "br-0123456789ab"
    read = (
        "-P FORWARD DROP\n-N PROVIDER\n"
        + "".join(f"-A PROVIDER {rule}\n" for rule in provider)
        + f"-A FORWARD {jump}\n-A FORWARD -j DOCKER-USER\n{rental_egress._FORWARD_MARK}\n"
        + f"-N DOCKER-USER\n-A DOCKER-USER {jump}\n-A DOCKER-USER -j {CHAINS[0]}\n{rental_egress._CHAIN_MARK}\n"
        + _listed(CHAINS[0], bridge)
    )
    assert list(rental_egress.miss_reasons(read, [bridge])) == missing


_BR = "br-0123456789ab"
# the host's routes: the uplink is the default route, libvirt's and Tailscale's networks are their own
_ROUTES = (
    "default via 192.0.2.1 dev eth0 proto dhcp src 192.0.2.10 metric 100\n"
    "198.51.100.0/24 dev virbr0 proto kernel scope link src 198.51.100.1\n"
    "203.0.113.0/24 dev tailscale0 table 52\n"
    "local 192.0.2.10 dev eth0 table local proto kernel scope host src 192.0.2.10\n"
)
# FORWARD rules ahead of the DOCKER-USER jump, and the chains they jump to, as each tool installs them
_LAYOUTS = {
    "tailscale": (
        ["-j ts-forward"],
        {
            "ts-forward": [
                "-i tailscale0 -j MARK --set-xmark 0x40000/0xff0000",
                "-m mark --mark 0x40000/0xff0000 -j ACCEPT",
                "-s 203.0.113.0/24 -o tailscale0 -j DROP",
                "-o tailscale0 -j ACCEPT",
            ]
        },
    ),
    "ufw": (
        ["-j ufw-before-logging-forward", "-j ufw-before-forward"],
        {
            "ufw-before-logging-forward": [],
            "ufw-before-forward": [
                "-m conntrack --ctstate RELATED,ESTABLISHED -j ACCEPT",
                "-p icmp -m icmp --icmp-type 3 -j ACCEPT",
                "-p icmp -m icmp --icmp-type 11 -j ACCEPT",
                "-p icmp -m icmp --icmp-type 12 -j ACCEPT",
                "-p icmp -m icmp --icmp-type 8 -j ACCEPT",
                "-j ufw-user-forward",
            ],
            "ufw-user-forward": [],
        },
    ),
    "libvirt": (
        [
            "-d 198.51.100.0/24 -o virbr0 -m conntrack --ctstate RELATED,ESTABLISHED -j ACCEPT",
            "-s 198.51.100.0/24 -i virbr0 -j ACCEPT",
            "-i virbr0 -o virbr0 -j ACCEPT",
            "-o virbr0 -j ACCEPT",
        ],
        {},
    ),
    # controls: a rule ahead that genuinely passes rental traffic to link-local
    "ufw-route-allow": (["-j ufw-before-forward"], {"ufw-before-forward": ["-j ufw-user-forward"], "ufw-user-forward": ["-j ACCEPT"]}),
    "uplink-accept": (["-o eth0 -j ACCEPT"], {}),
}


def _layout_read(layout: str, routes: str, marks: str) -> str:
    """The read as the host prints it: routes, raw and mangle rules, FORWARD and its chains, DOCKER-USER, ours."""
    forward, chains = _LAYOUTS[layout]
    return (
        f"{rental_egress._ROUTES_MARK}\n{routes}{rental_egress._MARKS_MARK}\n{marks}{rental_egress._HOST_MARK}\n"
        "-P FORWARD ACCEPT\n"
        + "".join(f"-A FORWARD {rule}\n" for rule in forward)
        + "-A FORWARD -j DOCKER-USER\n"
        + "".join(f"-N {name}\n" + "".join(f"-A {name} {rule}\n" for rule in rules) for name, rules in chains.items())
        + f"{rental_egress._FORWARD_MARK}\n-N DOCKER-USER\n-A DOCKER-USER -j {CHAINS[0]}\n{rental_egress._CHAIN_MARK}\n"
        + _listed(CHAINS[0], _BR)
    )


@pytest.mark.parametrize(
    ("layout", "routes", "marks", "missing"),
    [
        ("tailscale", _ROUTES, "", []),
        ("ufw", _ROUTES, "", []),
        ("libvirt", _ROUTES, "", []),
        # controls: each rule ahead counts once it can pass this traffic
        ("tailscale", _ROUTES + "default dev tailscale0 table 52\n", "", [_BR]),  # an exit node routes link-local there
        ("tailscale", _ROUTES, "-A PREROUTING -j MARK --set-xmark 0x40000/0xff0000\n", [_BR]),  # every packet marked
        ("libvirt", f"{rental_egress._UNREAD}\n", "", [_BR]),  # routes unread: an out-interface can be any
        ("tailscale", _ROUTES, f"{rental_egress._UNREAD}\n", [_BR]),  # marks unread: a mark can be any
        ("ufw-route-allow", _ROUTES, "", [_BR]),
        ("uplink-accept", _ROUTES, "", [_BR]),
    ],
    ids=[
        "tailscale",
        "ufw",
        "libvirt",
        "tailscale-exit-node",
        "mangle-marks-all",
        "routes-unread",
        "marks-unread",
        "ufw-route-allow",
        "uplink-accept",
    ],
)
def test_common_host_firewalls_ahead_of_the_docker_user_jump_count_only_what_reaches_link_local(
    layout, routes, marks, missing
):
    # PR review on lio#2544: Tailscale, ufw and libvirt put rules ahead of the jump that never pass rental traffic to
    # link-local (another out-interface, icmp only, a mark only their own traffic carries); a rule that can still does
    assert list(rental_egress.miss_reasons(_layout_read(layout, routes, marks), [_BR])) == missing


def test_the_read_script_sees_exactly_what_the_apply_script_writes(tmp_path):
    """The two scripts share one source: whatever the apply leaves in force, the read reports as present; a
    DOCKER-USER rule ahead of our jump that lets traffic through takes it out of force until the next apply."""
    env, state = _stub_host(tmp_path)
    bridges = ["br-0123456789ab", "docker0"]

    def read() -> list[str]:
        done = subprocess.run(["sh", "-c", rental_egress.link_local_read_script()], env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return list(rental_egress.miss_reasons(done.stdout, bridges))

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
        # stand 2544-15: replies only; a new link-local connection still reaches our drops. NEW among them does not
        ("ACCEPT -m conntrack --ctstate RELATED,ESTABLISHED", []),
        ("ACCEPT -m state --state ESTABLISHED", []),
        ("ACCEPT -m conntrack --ctstate NEW,ESTABLISHED", bridges),
        ("ACCEPT -m conntrack ! --ctstate RELATED,ESTABLISHED", bridges),
    ):
        (state / "DOCKER-USER").write_text(f"{ahead}\n" + (state / "DOCKER-USER").read_text())
        assert read() == []  # FORWARD reaches our chain itself: nothing in DOCKER-USER comes first
        forward = (state / "FORWARD").read_text()
        (state / "FORWARD").write_text("DOCKER-USER\n")  # an older release's host: our chain only behind DOCKER-USER
        assert read() == missing
        (state / "FORWARD").write_text(forward)
        apply()
        assert read() == []
    # stand 2544-27: with no FORWARD jump to DOCKER-USER no forwarded packet meets our drops, so none is in force
    (state / "FORWARD").write_text("")
    assert read() == bridges
    apply()  # the apply puts the jump back
    assert read() == []
    # stand 2544-27 at e855c68: a FORWARD rule ahead of the jump that lets traffic through shadows our drops; one that
    # drops, or matches another in-interface, does not
    jump = (state / "FORWARD").read_text()
    for ahead, missing in (
        ("ACCEPT", bridges),
        ("DROP", []),
        ("ACCEPT -i eth9", []),
        ("ACCEPT -i docker+", ["docker0"]),
        ("ACCEPT -m conntrack --ctstate RELATED,ESTABLISHED", []),  # stand 2544-27 at 2d32b30: replies only
    ):
        (state / "FORWARD").write_text(f"{ahead}\n{jump}")
        assert read() == missing
    # review at 0770b76: a jump to a host chain comes back on its RETURN or end, so only what that chain lets through
    # counts: one that logs and returns shadows nothing, one that accepts this bridge's traffic does
    for rules, missing in (
        ("-j LOG\n-j RETURN", []),
        ("", []),
        ("-i docker0 -j RETURN\n-j ACCEPT", bridges),
        ("-i docker0 -j ACCEPT", ["docker0"]),
        ("-j PROVIDER-INNER", []),  # nested: PROVIDER-INNER only logs
    ):
        (state / "PROVIDER").write_text(rules + "\n" if rules else "")
        (state / "PROVIDER-INNER").write_text("-j LOG\n")
        (state / "FORWARD").write_text(f"PROVIDER\n{jump}")
        assert read() == missing, rules
    (state / "PROVIDER").unlink()
    (state / "PROVIDER-INNER").unlink()
    # review at eed06b6: the read never lists the whole table (the stub refuses it, as an older release's chain can
    # make iptables do); a chain ahead of ours that cannot be listed counts as letting traffic through
    (state / "FORWARD").write_text(f"UNLISTABLE\n{jump}")
    assert read() == bridges
    (state / "FORWARD").write_text(jump)
    subprocess.run(["sh", "-c", link_local_cleanup_script()], env=env, check=True)
    assert read() == bridges


# the stub with `-S <chain>` listing that chain
_LISTING_STUB = _IPTABLES_STUB.replace(
    '  -S) echo "-N DOCKER-USER";',
    '  -S) [ "$chain" != DOCKER-USER ] && { [ -f "$STATE/$chain" ] || exit 1; echo "-N $chain"; '
    'sed "s/^/-A $chain /" "$STATE/$chain"; exit 0; }; '
    'echo "-N DOCKER-USER";',
)


def _stub_host(tmp_path, extra: str = ""):
    """The iptables stub with `-S <chain>` listing that chain; ``extra`` runs first in the stub (a delay, a fault)."""
    bin_dir, state = tmp_path / "bin", tmp_path / "state"
    bin_dir.mkdir()
    state.mkdir()
    stub = _LISTING_STUB.replace('chain=$2\n', f"chain=$2\n{extra}\n", 1)
    # plain iptables too: the probes fall back to it, and a runner's own (non-root) must never answer for the host
    for name in ("iptables-nft", "iptables-legacy", "iptables"):
        (bin_dir / name).write_text(stub)
        (bin_dir / name).chmod(0o755)
    (state / "DOCKER-USER").write_text("RETURN\n")
    return {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "STATE": str(state)}, state


def test_the_apply_puts_a_jump_to_our_chain_above_a_rule_that_lets_a_bridge_through(tmp_path):
    """A FORWARD accept for one bridge ahead of our drops (dockerd inserts some of a later network's rules at the top)
    keeps that bridge's traffic from them: the read names that rule, and the apply puts a jump to our chain just above
    it, so the next read finds the bridge guarded instead of missing on every cycle. The host's rules keep their order."""
    env, state = _stub_host(tmp_path)
    bridges = ["br-0123456789ab", "docker0"]

    def read() -> dict[str, str]:
        done = subprocess.run(["sh", "-c", rental_egress.link_local_read_script()], env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return rental_egress.miss_reasons(done.stdout, bridges)

    def apply():
        subprocess.run(["sh", "-c", link_local_drop_script(*bridges[:1], bridges[1:])], env=env, check=True)

    (state / "FORWARD").write_text("DOCKER-USER\n")
    apply()
    assert read() == {}
    (state / "FORWARD").write_text("ACCEPT -i br-0123456789ab\nDOCKER-USER\n")  # our own jump gone, an accept on top
    assert read() == {"br-0123456789ab": "FORWARD rule ahead lets it through: -j ACCEPT -i br-0123456789ab"}
    apply()
    ours = (state / "FORWARD").read_text().splitlines()[0]
    assert ours in rental_egress.FORWARD_CHAINS
    assert (state / "FORWARD").read_text().splitlines() == [ours, "LIUM-EGRESS-FWD-A", "ACCEPT -i br-0123456789ab", "DOCKER-USER"]
    assert read() == {}
    apply()  # the swap: one jump to the other chain, in the same place
    assert (state / "FORWARD").read_text().splitlines() == [
        next(chain for chain in rental_egress.FORWARD_CHAINS if chain != ours),
        "LIUM-EGRESS-FWD-B",
        "ACCEPT -i br-0123456789ab",
        "DOCKER-USER",
    ]
    assert read() == {}


def test_a_failed_forward_jump_keeps_the_previous_chain_in_force(tmp_path):
    """The old chain is unhooked and flushed only after the jump to the new one is in FORWARD: a failed insert reports
    the failure and leaves the previous drops where they were."""
    env, state = _stub_host(tmp_path)
    bridges = ["br-0123456789ab", "docker0"]
    script = link_local_drop_script(*bridges[:1], bridges[1:])
    subprocess.run(["sh", "-c", script], env=env, check=True)
    first = (state / "FORWARD").read_text().splitlines()
    (state / "FLUSHED_ACTIVE").unlink(missing_ok=True)
    stub = (tmp_path / "bin" / "iptables-nft").read_text()
    for name in ("iptables-nft", "iptables-legacy"):
        (tmp_path / "bin" / name).write_text(
            stub.replace("chain=$2\n", 'chain=$2\n[ "$1 $2 $3" = "-I FORWARD 1" ] && exit 1\n', 1)
        )

    done = subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True)

    assert done.returncode == 4 and "FORWARD jump not inserted" in done.stderr
    assert (state / "FORWARD").read_text().splitlines() == first
    assert not (state / "FLUSHED_ACTIVE").exists()
    read = subprocess.run(["sh", "-c", rental_egress.link_local_read_script()], env=env, capture_output=True, text=True)
    assert rental_egress.miss_reasons(read.stdout, bridges) == {}


def test_an_older_release_flushing_docker_users_chains_leaves_forwards_own_guard(tmp_path):
    """Review at 52ab42a: a release that knows only CHAINS swaps and flushes them through DOCKER-USER. FORWARD's own
    jump goes to a chain of its own, so an accept ahead of DOCKER-USER still meets our drops."""
    env, state = _stub_host(tmp_path)
    bridges = ["br-0123456789ab", "docker0"]
    (state / "FORWARD").write_text("ACCEPT -i br-0123456789ab\nDOCKER-USER\n")
    subprocess.run(["sh", "-c", link_local_drop_script(*bridges[:1], bridges[1:])], env=env, check=True)

    for chain in CHAINS:
        (state / chain).write_text("")  # what an older release's swap can leave in them

    read = subprocess.run(["sh", "-c", rental_egress.link_local_read_script()], env=env, capture_output=True, text=True)
    assert rental_egress.miss_reasons(read.stdout, bridges) == {}
    ours = (state / "FORWARD").read_text().splitlines()[0]
    assert ours in rental_egress.FORWARD_CHAINS
    assert all(line.endswith("-j DROP") for line in (state / ours).read_text().splitlines())


def test_executor_v1_218_cannot_replace_the_forward_guard():
    chains = {"LIUM-EGRESS-FWD-A", "LIUM-EGRESS-FWD-B"}
    boot_paths = {
        "/etc/lium/rental-egress-forward-boot.sh",
        "/etc/systemd/system/docker.service.d/lium-rental-egress-forward.conf",
        "/etc/systemd/system/lium-rental-egress-forward-boot.service",
    }

    forward_paths = {
        rental_egress.BOOT_FORWARD_SCRIPT,
        rental_egress.BOOT_FORWARD_DROPIN,
        rental_egress.BOOT_FORWARD_UNIT,
    }

    assert chains.isdisjoint(rental_egress.FORWARD_CHAINS)
    assert boot_paths.isdisjoint(forward_paths)


def _verdict(state, bridge: str, chain: str = "FORWARD") -> str | None:
    """What the stub's rules do to tcp from ``bridge`` to the metadata address: walked rule by rule from ``chain``,
    into each chain a rule jumps to, back on its RETURN or end. None: nothing decided (FORWARD's policy)."""
    for line in (state / chain).read_text().splitlines():
        tokens = line.split()
        if not tokens:
            continue
        target = rental_egress._target(tokens) if tokens[0].startswith("-") else tokens[0]
        if not rental_egress._matches(tokens if tokens[0].startswith("-") else tokens[1:], bridge):
            continue
        if target is None:  # counter-only rule, continue walking
            continue
        if target in ("ACCEPT", "DROP", "RETURN"):
            return None if target == "RETURN" else target
        if (state / target).exists() and (decided := _verdict(state, bridge, target)):
            return decided
    return None


def test_an_older_release_cleanup_deletes_its_chains_while_forwards_chain_keeps_its_drops(tmp_path):
    """Review at 0ecc1e3: the older release's cleanup (DOCKER-USER's jumps out, then flush and delete each of CHAINS)
    still deletes them, as no rule of ours names one; FORWARD's chain stays hooked with its own drops."""
    env, state = _stub_host(tmp_path)
    (state / "FORWARD").write_text("DOCKER-USER\n")
    subprocess.run(["sh", "-c", link_local_drop_script("br-0123456789ab", ["docker0"])], env=env, check=True)
    older = "; ".join(
        f"while iptables-nft -D DOCKER-USER -j {c} 2>/dev/null; do :; done; iptables-nft -F {c} && iptables-nft -X {c} "
        "|| exit 1"
        for c in CHAINS
    )

    done = subprocess.run(["sh", "-c", older], env=env, capture_output=True, text=True)

    assert done.returncode == 0, done.stderr
    assert not set(CHAINS) & {p.name for p in state.iterdir()}
    ours = (state / "FORWARD").read_text().splitlines()[0]
    assert ours in rental_egress.FORWARD_CHAINS
    assert [_verdict(state, bridge) for bridge in ("br-0123456789ab", "docker0")] == ["DROP", "DROP"]


def test_forwards_chains_never_name_docker_users_so_an_older_cleanup_can_delete_them():
    """Review at 5f9767c: iptables refuses to delete a chain another chain jumps to, and a release that knows only
    CHAINS deletes them in its cleanup. Neither the apply nor the FORWARD boot copy ever writes such a jump."""
    script = link_local_drop_script("br-0123456789ab", ["docker0"], "/r")
    for chain in CHAINS:
        assert f"-j {chain}" not in script.replace(f"DOCKER-USER -j {chain}", "")


def test_cleanup_removes_forwards_chains_and_docker_users(tmp_path):
    env, state = _stub_host(tmp_path)
    subprocess.run(["sh", "-c", link_local_drop_script("br-0123456789ab", [])], env=env, check=True)

    done = subprocess.run(["sh", "-c", link_local_cleanup_script()], env=env, capture_output=True, text=True)

    assert done.returncode == 0, done.stderr
    assert not {*CHAINS, *rental_egress.FORWARD_CHAINS} & {p.name for p in state.iterdir()}


@pytest.mark.parametrize(
    "before, after",
    [
        # the host's own drop and reject stay ahead; our jump goes just before the accept
        (
            ["DROP -d 10.0.0.0/8", "REJECT -d 192.168.0.0/16", "ACCEPT -i br-0123456789ab", "DOCKER-USER"],
            ["DROP -d 10.0.0.0/8", "REJECT -d 192.168.0.0/16", "OURS", "ACCEPT -i br-0123456789ab", "DOCKER-USER"],
        ),
        # a jump into a host chain can accept: ours goes ahead of it
        (["LOG", "HOST-FWD", "DOCKER-USER"], ["LOG", "OURS", "HOST-FWD", "DOCKER-USER"]),
        # a goto into a host chain can accept just the same
        (["-d 10.0.0.0/8 -g HOST-FWD", "DOCKER-USER"], ["OURS", "-d 10.0.0.0/8 -g HOST-FWD", "DOCKER-USER"]),
        (["DROP -d 10.0.0.0/8", "DOCKER-USER", "ACCEPT"], ["DROP -d 10.0.0.0/8", "OURS", "DOCKER-USER", "ACCEPT"]),
        # DOCKER-USER is a host chain that can accept too
        (["DOCKER-USER", "DROP -d 10.0.0.0/8", "ACCEPT"], ["OURS", "DOCKER-USER", "DROP -d 10.0.0.0/8", "ACCEPT"]),
        # review at e73a380: the host's drop stays ahead of DOCKER-USER's accept; none of the host's rules moves
        (
            ["ACCEPT -i eth0", "DROP -d 10.0.0.0/8", "DOCKER-USER"],
            ["OURS", "ACCEPT -i eth0", "DROP -d 10.0.0.0/8", "DOCKER-USER"],
        ),
    ],
)
def test_the_forward_jump_goes_just_ahead_of_the_first_rule_that_can_let_traffic_through(tmp_path, before, after):
    env, state = _stub_host(tmp_path)
    (state / "FORWARD").write_text("".join(f"{rule}\n" for rule in before))
    (state / "DOCKER-USER").write_text("ACCEPT -d 10.0.0.0/8\nRETURN\n")

    subprocess.run(["sh", "-c", link_local_drop_script("br-0123456789ab", [])], env=env, check=True)

    ours = rental_egress.FORWARD_CHAINS[0]
    assert (state / "FORWARD").read_text().splitlines() == [
        target for rule in after for target in ([ours, "LIUM-EGRESS-FWD-A"] if rule == "OURS" else [rule])
    ]
    assert (state / "DOCKER-USER").read_text().splitlines()[1:] == ["ACCEPT -d 10.0.0.0/8", "RETURN"]


def test_a_forward_without_a_jump_to_docker_user_gets_one_behind_the_hosts_drops(tmp_path):
    """Stand 2678-04: the rules living in DOCKER-USER see forwarded traffic only through FORWARD's jump to it."""
    env, state = _stub_host(tmp_path)
    (state / "FORWARD").write_text("DROP -d 10.0.0.0/8\nACCEPT -i eth0\n")

    subprocess.run(["sh", "-c", link_local_drop_script("br-0123456789ab", [])], env=env, check=True)

    ours = rental_egress.FORWARD_CHAINS[0]
    assert (state / "FORWARD").read_text().splitlines() == ["DROP -d 10.0.0.0/8", ours, "LIUM-EGRESS-FWD-A", "DOCKER-USER", "ACCEPT -i eth0"]


_FORWARD_UNLISTABLE = (
    '[ "$op $chain" = "-S FORWARD" ] && { echo "iptables v1.8.7 (nf_tables): chain \\`FORWARD\' is incompatible, '
    "use 'nft' tool.\" >&2; exit 1; }"
)


@pytest.mark.parametrize("docker_jump", [True, False], ids=["docker-jump", "no-docker-jump"])
@pytest.mark.parametrize("copy", ["apply", "forward-boot-copy"])
def test_a_forward_its_iptables_cannot_list_still_gets_the_drops(tmp_path, docker_jump, copy):
    """An iptables that cannot list FORWARD while -C and -I work: the drops are written all the same, our drop-only
    FORWARD jump goes first, a missing jump to DOCKER-USER is appended (never ahead of the host's unseen rules) and the
    apply says FORWARD was not listed."""
    env, state = _stub_host(tmp_path, _FORWARD_UNLISTABLE)
    (state / "FORWARD").write_text("DOCKER-USER\nACCEPT\n" if docker_jump else "ACCEPT\n")
    script = (
        link_local_drop_script("br-0123456789ab", ["docker0"])
        if copy == "apply"
        else "; ".join(rental_egress._steps(rental_egress._drop_steps("br-0123456789ab", ["docker0"], forward_only=True)))
    )

    done = subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True)

    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines().count(rental_egress.FORWARD_UNLISTED) == 1
    ours = rental_egress.FORWARD_CHAINS[0]
    expected = [ours, "DOCKER-USER", "ACCEPT"] if docker_jump else [ours, "ACCEPT", "-j DOCKER-USER"]  # -A: the stub keeps the rule as written
    if copy == "apply":
        expected.insert(1, "LIUM-EGRESS-FWD-A")
    assert (state / "FORWARD").read_text().splitlines() == expected
    bridges = ("br-0123456789ab", "docker0")
    assert [_verdict(state, bridge) for bridge in bridges] == ["DROP", "DROP"]
    if copy == "apply":
        assert [_verdict(state, bridge, "DOCKER-USER") for bridge in bridges] == ["DROP", "DROP"]


_COMMENTED_ACCEPT = '-A FORWARD -i br-0123456789ab -m comment --comment "keep -j DROP here" -j ACCEPT'


@pytest.mark.parametrize(
    ("ahead", "at"),
    [
        ([_COMMENTED_ACCEPT], 1),  # a comment that reads "-j DROP" never makes an accept drop-only
        (['-A FORWARD -m comment --comment "a \\"-j ACCEPT\\" note" -j DROP', _COMMENTED_ACCEPT], 2),
        (["-A FORWARD -m comment --comment -j -j DROP", "-A FORWARD -j ACCEPT"], 2),  # one-word comment "-j"
    ],
)
def test_the_forward_jump_goes_ahead_of_an_accept_whatever_its_comment_says(tmp_path, ahead, at):
    """FORWARD's own jump goes just ahead of the first rule that can let traffic through, read as iptables quotes it."""
    ipt = tmp_path / "ipt"
    ipt.write_text("#!/bin/sh\ncat <<'EOF'\n-P FORWARD DROP\n" + "\n".join(ahead) + "\n-A FORWARD -j DOCKER-USER\nEOF\n")
    ipt.chmod(0o755)
    script = f'IPT={ipt}; FU=; {rental_egress._FORWARD_AT}; echo "AT=$AT"'

    done = subprocess.run(["sh", "-c", script], capture_output=True, text=True)

    assert done.stdout.splitlines()[-1] == f"AT={at}", done.stderr


def test_the_read_never_takes_a_commented_accept_ahead_of_our_jump_for_a_drop():
    """The read judges a FORWARD rule by its own target, never by words inside a quoted comment."""
    ahead: list[list[str]] = []
    listing = f"-P FORWARD DROP\n{_COMMENTED_ACCEPT}\n-A FORWARD -j {rental_egress.FORWARD_CHAINS[0]}\n"

    assert rental_egress._ahead_of(listing, "FORWARD", rental_egress.FORWARD_CHAINS, ahead)
    assert ahead == [["-i", "br-0123456789ab", "-m", "comment", "--comment", "keep -j DROP here", "-j", "ACCEPT"]]
    assert rental_egress._lets_through_from(ahead[0], "br-0123456789ab")
    assert rental_egress._rule_tokens('-A FORWARD -m comment --comment "open -j ACCEPT') == [
        "-A", "FORWARD", "-j", "UNREADABLE"
    ]


@pytest.mark.parametrize(
    "comment",
    ["-i", "-p", "-d", "--dport", "--ctstate", "--mark", "!", "--comment", '"-i eth9"', '"-d 10.0.0.0/8"'],
)
def test_a_comment_is_never_read_as_a_condition_that_keeps_an_accept_off_our_traffic(comment):
    """Whatever a comment says (an option word, one-word or quoted), the accept after it still lets our traffic past."""
    assert rental_egress._lets_through_from(
        rental_egress._rule_tokens(f"-A FORWARD -m comment --comment {comment} -j ACCEPT")[2:], "br-0123456789ab"
    )
    # a real condition after the comment still counts
    assert not rental_egress._lets_through_from(
        rental_egress._rule_tokens(f"-A FORWARD -m comment --comment {comment} -i eth9 -j ACCEPT")[2:],
        "br-0123456789ab",
    )


@pytest.mark.parametrize("both_jumped", [False, True], ids=["repeat-apply", "both-chains-jumped"])
def test_a_repeat_apply_on_an_unlistable_forward_never_rebuilds_the_chain_in_force(tmp_path, both_jumped):
    """With FORWARD unlistable, the chain to rebuild is the one FORWARD does not jump to: the one in force keeps its
    drops until the other is hooked; when both are jumped to, neither is touched and the apply fails."""
    env, state = _stub_host(tmp_path, _FORWARD_UNLISTABLE)
    (state / "FORWARD").write_text("DOCKER-USER\nACCEPT\n")
    script = link_local_drop_script("br-0123456789ab", [])
    subprocess.run(["sh", "-c", script], env=env, check=True, capture_output=True)
    first, second = rental_egress.FORWARD_CHAINS
    assert (state / "FORWARD").read_text().splitlines()[0] == first
    if both_jumped:
        (state / "FORWARD").write_text(f"{first}\n{second}\nDOCKER-USER\nACCEPT\n")
    in_force = (state / first).read_text()

    done = subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True)

    if both_jumped:
        assert done.returncode != 0 and "chain in force unknown" in done.stderr
        assert (state / first).read_text() == in_force
        return
    assert done.returncode == 0, done.stderr
    assert (state / "FORWARD").read_text().splitlines() == [second, "LIUM-EGRESS-FWD-B", "DOCKER-USER", "ACCEPT"]
    assert _verdict(state, "br-0123456789ab") == "DROP"


# iptables-nft 1.8.7 lists a chain that does not exist as an incompatible one
_LISTS_MISSING_AS_INCOMPATIBLE = (
    'case "$op" in -L|-S) [ -n "$chain" ] && [ "$chain" != FORWARD ] && [ ! -f "$STATE/$chain" ] && '
    "{ echo \"iptables v1.8.7 (nf_tables): chain \\`$chain' in table \\`filter' is incompatible, use 'nft' tool.\" >&2; "
    "exit 1; };; esac"
)


@pytest.mark.parametrize("docker_user", [True, False], ids=["chains-missing", "docker-user-missing"])
def test_cleanup_on_an_iptables_that_lists_a_missing_chain_as_incompatible_exits_clean(tmp_path, docker_user):
    """Stand 2678-03: a chain that is not there is done, whatever the listing error says."""
    env, state = _stub_host(tmp_path, _LISTS_MISSING_AS_INCOMPATIBLE)
    if not docker_user:
        (state / "DOCKER-USER").unlink()
    (state / "FORWARD").write_text("ACCEPT\n")

    done = subprocess.run(["sh", "-c", link_local_cleanup_script()], env=env, capture_output=True, text=True)

    assert done.returncode == 0, done.stderr
    assert not {*CHAINS, *rental_egress.FORWARD_CHAINS} & {p.name for p in state.iterdir()}


def test_cleanup_still_reports_a_chain_that_exists_but_cannot_be_listed(tmp_path):
    env, state = _stub_host(tmp_path, '[ "$op $chain" = "-L LIUM-EGRESS-HOST-A" ] && { echo "incompatible" >&2; exit 1; }')
    (state / "FORWARD").write_text("")
    (state / CHAINS[0]).write_text("-j DROP\n")

    done = subprocess.run(["sh", "-c", link_local_cleanup_script()], env=env, capture_output=True, text=True)

    assert done.returncode == 4 and "incompatible" in done.stderr
    assert (state / CHAINS[0]).exists()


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
    # the executor's own shell (the route to the host is decided elsewhere): the read runs here like the swap
    monkeypatch.setattr(rental_egress, "_helper", lambda script, generation=None: helper_command(script, generation))
    # the read's listing of our chain is slow, so the swap starts while the read is between its two calls
    env, _ = _stub_host(tmp_path, f'case "$1 $2" in "-S {CHAINS[0]}"|"-S {CHAINS[1]}") sleep 0.5 ;; esac')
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


@_FAIL_CLOSED_READ_OFF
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
    assert len(_helper_calls(ssh)) == 1 and _read_only(ssh)  # the rules, once; a miss needs no boot-copy read


@_FAIL_CLOSED_READ_OFF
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


@_FAIL_CLOSED_READ_OFF
@pytest.mark.parametrize(
    ("template_name", "published"),
    [
        # hidden at once: its own VERIFICATION_FAILED entry, not replaced by the held miss
        ("GpuFingerprintMessages.UUID_CHANGED", ["VERIFICATION_FAILED"]),
        # keeps the stored list (None), which the held miss would have replaced
        ("GpuLossHoldMessages.POD_UNREAD", None),
        # stand check 2544-34: a lost transport read nothing, so the held miss is not published alone (the
        # service sends a transport-ended run's empty list as None)
        ("TenantEnforcementMessages.EXECUTOR_TRANSPORT_UNREACHABLE", []),
        ("RentalVerificationMessages.FILLER_TRANSPORT_UNREACHABLE", []),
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


@pytest.mark.asyncio
async def test_the_create_reads_every_rental_bridge_back_on_one_ssh_connection(monkeypatch):
    # 8 Dec 2026: one connection per read command made the step about 9 s of every create's time to running
    from services import docker_service

    events = []
    monkeypatch.setattr(docker_service, "ExecutorApiClient", _executor(events, True))
    reads = _reads(events, True)
    dials = []

    def connect():
        dials.append(1)
        return reads()

    await asyncio.wait_for(
        docker_service.require_rental_egress_rules(connect, SimpleNamespace(), None, "miner-hk"), 5
    )

    assert "read" in [e[0] for e in events]
    assert len(dials) == 1


@pytest.mark.asyncio
async def test_on_a_one_session_host_every_read_on_the_shared_connection_is_answered(monkeypatch, caplog):
    # sshd (MaxSessions 1) refuses a session opened before its loop has freed the last one; a request it answers
    # comes after that free
    from services import docker_service

    events = []
    monkeypatch.setattr(docker_service, "ExecutorApiClient", _executor(events, True))
    reads = _reads(events, True)

    @contextlib.asynccontextmanager
    async def connect():
        async with reads() as inner:

            class OneSessionHost:
                last_session_freed = True

                async def run(self, command):
                    if not self.last_session_freed:
                        raise asyncssh.ChannelOpenError(asyncssh.OPEN_ADMINISTRATIVELY_PROHIBITED, "open failed")
                    self.last_session_freed = False
                    return await inner.run(command)

                async def _make_global_request(self, request):
                    self.last_session_freed = True

                def abort(self):
                    inner.abort()

            yield OneSessionHost()

    executor_apply = await asyncio.wait_for(
        docker_service.require_rental_egress_rules(connect, SimpleNamespace(), None, "miner-hk"), 5
    )

    assert executor_apply is not None
    assert [e[0] for e in events] == ["apply", "read", "aborted"]
    assert "did not complete" not in caplog.text


@pytest.mark.asyncio
async def test_a_pre_start_read_back_judges_its_own_bridge_never_another_creates_new_one():
    # PR review on lio#2544: create B made its bridge and its apply has not run yet. Create A's read-back before its
    # start passes on A's own bridge; B's own read-back still refuses B until its bridge has its rules
    async with _reads([], "fresh")() as conn:
        found, error = await rental_egress.verify_rules(conn.run, required_network_id=LEGACY_NET_ID)
        assert error is None and found["missing"] == []
        found, error = await rental_egress.verify_rules(conn.run, required_network_id=FRESH_NET_ID)
        assert error is None and found["missing"] == [f"br-{FRESH_NET_ID[:12]}"]


@_FAIL_CLOSED_READ_OFF
@pytest.mark.asyncio
async def test_a_capable_executor_whose_version_is_briefly_unreadable_still_has_its_rules_read(monkeypatch):
    # stand check: a /version that cannot be read at the moment never skips the read-back of an executor last seen
    # applying the rules; a readable answer without the capability (a downgrade) puts it back on the older path
    from services import docker_service, executor_api_client
    from services.executor_api_client import Advertised
    from services.rental_docker_sdk import ContainerCreateRefused

    monkeypatch.setattr(executor_api_client, "_APPLIES_RENTAL_EGRESS", set())
    monkeypatch.setattr(docker_service, "HELPER_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(docker_service, "_OWN_SSH_CONNECTION_MARGIN_SEC", 0)
    executor = SimpleNamespace(uuid="e1", address="203.0.113.7", port=8080)
    answers = iter([
        Advertised({rental_egress.RENTAL_EGRESS_CAPABILITY}, answered=True),
        Advertised(set()),  # unreadable at the moment
        Advertised(set(), answered=True),  # answered without it
    ])
    events = []

    class Client(_executor(events, True)):
        async def advertised(self, executor_info):
            return next(answers)

    monkeypatch.setattr(docker_service, "ExecutorApiClient", Client)

    async def create():
        await docker_service.require_rental_egress_rules(_reads(events, False), executor, None, "miner-hk")

    for _ in range(2):  # seen capable, then unreadable: both read back missing and refused
        with pytest.raises(ContainerCreateRefused):
            await asyncio.wait_for(create(), 5)
    assert [e[0] for e in events] == ["apply", "read"] * 2
    events.clear()

    async def write(run):
        events.append(("write", True))
        return {}, None

    monkeypatch.setattr(docker_service, "apply_rules", write, raising=False)
    # the downgrade: the validator writes them over SSH and reads them back, as for any older executor
    with pytest.raises(ContainerCreateRefused):
        await asyncio.wait_for(create(), 5)
    assert [e[0] for e in events] == ["write", "read"]


@pytest.mark.asyncio
async def test_a_pod_bridge_whose_pod_is_stopped_or_not_started_yet_is_guarded():
    # no pod runs: the labelled bridge of a stopped or just-created pod is still in the rules (DAH-6737)
    ssh = _ssh(labelled=f"{LEGACY_NET_ID}\n", legacy_nets=f"{LEGACY_NET_ID} bridge <no value>")

    guarded, error = await rental_egress_guard.apply_rental_egress_guard(ssh)

    assert error is None and guarded["legacy_bridges"] == [f"br-{LEGACY_NET_ID[:12]}"]
    [helper] = _helper_calls(ssh)
    assert f"br-{LEGACY_NET_ID[:12]}; do" in helper


@pytest.mark.asyncio
async def test_an_unreadable_pod_bridge_list_leaves_the_rules_as_they_are():
    ssh = _ssh(labelled_rc=1)
    with pytest.raises(rental_egress_guard.InventoryUnknown):
        await rental_egress_guard.apply_rental_egress_guard(ssh)
    assert not _helper_calls(ssh)


# dockerd as a non-root executor reaches it: records the run, then runs the command after the image as the container would
_DOCKER_STUB = r"""#!/bin/sh
printf '%s\n' "$*" >> "$STATE/docker_run"
while [ "$1" != "docker.io/library/alpine:3.19" ]; do shift; done; shift
exec "$@"
"""


@pytest.mark.parametrize("script", ["apply", "cleanup"])
def test_an_executor_not_running_as_root_gets_the_guard_through_the_privileged_helper(tmp_path, monkeypatch, script):
    # DAH-6737: the host lock, nsenter and iptables need root; a non-root executor reaches dockerd, so the same script
    # runs in the validator's alpine helper, privileged with the host's PIDs, and still uses only the host's iptables
    bin_dir, state = tmp_path / "bin", tmp_path / "state"
    bin_dir.mkdir()
    state.mkdir()
    for name, body in (
        ("iptables-nft", _IPTABLES_STUB),
        ("iptables-legacy", _IPTABLES_STUB),
        ("nsenter", _HOST_NSENTER_STUB),
        ("id", '#!/bin/sh\n[ "$1" = -u ] && echo 1000 || echo provider\n'),
        ("docker", _DOCKER_STUB),
    ):
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    (state / "DOCKER-USER").write_text("RETURN\n")
    body = link_local_drop_script("br-0123456789ab", []) if script == "apply" else link_local_cleanup_script()
    monkeypatch.setattr(rental_egress, "HOST_LOCK", str(tmp_path / "lock" / "apply.lock"))
    command = rental_egress_guard._helper(body).replace("/usr/bin/docker", str(bin_dir / "docker"))
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "STATE": str(state)}

    done = subprocess.run(["sh", "-c", command], env=env, capture_output=True, text=True)

    assert done.returncode == 0, done.stderr
    [run] = (state / "docker_run").read_text().splitlines()
    assert run.startswith("run --rm --privileged --pid=host --network host docker.io/library/alpine:3.19 /bin/sh -c ")
    assert set((state / "host_exec").read_text().split()) == {"iptables-nft"}
    if script == "apply":
        [(_, rules)] = _jumps_and_rules(state)
        assert rules == _drops("br-0123456789ab")


@pytest.mark.parametrize("missing", ["host-pid1", "timeout"])
def test_a_root_executor_that_cannot_reach_the_host_itself_uses_the_helper(tmp_path, monkeypatch, missing):
    # prod 19 Nov: "/proc/1/root/run: Read-only file system" (PID 1 is the executor's own) and "timeout: not found"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "id").write_text('#!/bin/sh\n[ "$1" = -u ] && echo 0 || echo root\n')
    (bin_dir / "docker").write_text('#!/bin/sh\necho helper > "$STATE"\n')
    for name in ("id", "docker"):
        (bin_dir / name).chmod(0o755)
    host_run = tmp_path / "host" / "run"
    host_run.mkdir(parents=True)
    if missing == "host-pid1":
        if os.geteuid() == 0:
            pytest.skip("root writes a read-only directory")
        host_run.chmod(0o555)
    monkeypatch.setattr(rental_egress, "HOST_LOCK", str(host_run / "lock" / "apply.lock"))
    command = rental_egress_guard._helper("touch ran").replace("/usr/bin/docker", str(bin_dir / "docker"))
    path = f"{bin_dir}:{os.environ['PATH']}" if missing == "host-pid1" else str(bin_dir)
    if missing == "host-pid1":
        (bin_dir / "nsenter").write_text("#!/bin/sh\n")
        (bin_dir / "nsenter").chmod(0o755)
    env = {**os.environ, "PATH": path, "STATE": str(tmp_path / "state")}

    done = subprocess.run(["/bin/sh", "-c", command], env=env, capture_output=True, text=True, cwd=tmp_path)
    host_run.chmod(0o755)

    assert done.returncode == 0, done.stderr
    assert (tmp_path / "state").read_text().strip() == "helper" and not (tmp_path / "ran").exists()


def test_a_root_executor_runs_no_container(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("id", "nsenter"):
        (bin_dir / name).write_text('#!/bin/sh\n[ "$1" = -u ] && echo 0 || echo root\n')
        (bin_dir / name).chmod(0o755)
    monkeypatch.setattr(rental_egress, "HOST_LOCK", str(tmp_path / "host" / "run" / "lock" / "apply.lock"))
    (tmp_path / "host" / "run").mkdir(parents=True)
    command = rental_egress_guard._helper("touch ran").replace("/usr/bin/docker", "false")
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}

    done = subprocess.run(["sh", "-c", command], env=env, capture_output=True, text=True, cwd=tmp_path)

    assert done.returncode == 0, done.stderr
    assert (tmp_path / "ran").exists()


@pytest.mark.parametrize("pod_count", [32, 36, 128])
def test_apply_and_read_commands_for_pod_bridges_still_start(pod_count):
    """Stand 2678-02: the shell gets the whole command as one argument, and the kernel refuses one over 128 KiB
    (E2BIG), so nothing applies. The executor inventories every labelled pod bridge, stopped pods' too."""
    bridges = [f"br-{i:012x}" for i in range(pod_count)]
    # The template and default bridge also need rules, but only pod bridges have counters.
    script = link_local_drop_script("br-ffffffffffff", ["docker0", *bridges], counted=bridges)
    read = rental_egress.boot_restore_read_script(["br-ffffffffffff", "docker0", *bridges])
    for command in (rental_egress._helper(script, "7"), rental_egress._helper(read)):
        assert len(command.encode()) < 131072
        subprocess.run(["/bin/true", command], check=True)  # what the kernel takes as one argument


@pytest.mark.parametrize("script", ["apply", "cleanup"])
def test_chains_another_iptables_build_wrote_never_fail_the_guard(tmp_path, script):
    # DAH-6737: an older release's chains, written by a newer iptables-nft, are unreadable for the host's own; the
    # guard never reads, flushes or removes them, so it applies (or cleans up) its own chains regardless
    bin_dir, state = tmp_path / "bin", tmp_path / "state"
    bin_dir.mkdir()
    state.mkdir()
    old = ("LIUM-RENTAL-EGRESS-A", "LIUM-RENTAL-EGRESS-B")
    stub = _IPTABLES_STUB.replace(
        'chain=$2\n',
        'chain=$2\ncase "$chain $4" in *LIUM-RENTAL-EGRESS-*) '
        'echo "iptables v1.8.7 (nf_tables): chain is incompatible, use \'nft\' tool." >&2; exit 1;; esac\n',
    )
    for name in ("iptables-nft", "iptables-legacy"):
        (bin_dir / name).write_text(stub)
        (bin_dir / name).chmod(0o755)
    (state / "DOCKER-USER").write_text("".join(f"{c}\n" for c in old))
    for chain in old:
        (state / chain).write_text("-j DROP\n")
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "STATE": str(state)}
    body = link_local_drop_script("br-bbbbbbbbbbbb", []) if script == "apply" else link_local_cleanup_script()

    done = subprocess.run(["sh", "-c", body], env=env, capture_output=True, text=True)

    assert done.returncode == 0, done.stderr
    assert not set(old) & set(CHAINS)
    if script == "apply":
        assert _jumps_and_rules(state)[0][0] in CHAINS
    # a jump this iptables cannot remove is reported apart from our own rules (F-12)
    assert "old jump to LIUM-RENTAL-EGRESS-A not detached" in done.stdout


def _host(tmp_path, monkeypatch):
    """A host with the iptables stub as its iptables, the lock and the rule generation in tmp."""
    bin_dir, state = tmp_path / "bin", tmp_path / "state"
    bin_dir.mkdir()
    state.mkdir()
    for name in ("iptables-nft", "iptables-legacy"):
        (bin_dir / name).write_text(_IPTABLES_STUB)
        (bin_dir / name).chmod(0o755)
    (state / "DOCKER-USER").write_text("RETURN\n")
    lock_dir = tmp_path / "lock"
    monkeypatch.setattr(rental_egress, "HOST_LOCK", str(lock_dir / "apply.lock"))
    monkeypatch.setattr(rental_egress, "HOST_GENERATION", str(lock_dir / "generation"))
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "STATE": str(state)}
    return bin_dir, state, env


def test_a_periodic_run_whose_inventory_predates_a_pods_guard_never_removes_its_bridge(tmp_path, monkeypatch):
    """F-14: a periodic run reads the host before pod B's bridge exists; B's pre-start guard then applies B; the
    periodic run's older set must not replace B's rules, so it is refused as stale and reads the host again."""
    _bin, state, env = _host(tmp_path, monkeypatch)
    periodic_generation = "0"  # read before its inventory, as apply_rental_egress_guard does
    b_rules = _drops("br-bbbbbbbbbbbb")

    pre_start = locked_script(link_local_drop_script("br-aaaaaaaaaaaa", ["br-bbbbbbbbbbbb"]), "0")
    assert subprocess.run(["sh", "-c", pre_start], env=env, capture_output=True).returncode == 0
    stale = locked_script(link_local_drop_script("br-aaaaaaaaaaaa", []), periodic_generation)
    late = subprocess.run(["sh", "-c", stale], env=env, capture_output=True, text=True)

    assert late.returncode == rental_egress_guard.STALE_INVENTORY_EXIT, late.stderr
    [(_, rules)] = _jumps_and_rules(state)
    assert set(b_rules) <= set(rules)  # still covered after the late periodic run


@pytest.mark.asyncio
async def test_a_stale_inventory_is_read_again_then_given_up_as_unknown(monkeypatch):
    ssh = _ssh(helper_rc=rental_egress_guard.STALE_INVENTORY_EXIT)
    with pytest.raises(rental_egress_guard.InventoryUnknown):
        await rental_egress_guard.apply_rental_egress_guard(ssh)
    assert len(_helper_calls(ssh)) == rental_egress_guard.INVENTORY_ATTEMPTS
    assert sum(_is_generation_read(c) for c in ssh.calls) == rental_egress_guard.INVENTORY_ATTEMPTS


@pytest.mark.asyncio
async def test_the_pre_start_guard_reads_again_until_concurrent_guards_settle():
    # four creates on one host: the last one loses three lock rounds and must still apply, not be refused
    stale = rental_egress_guard.STALE_INVENTORY_EXIT
    ssh = _ssh(helper_rc=[stale, stale, stale, stale, 0])
    _, error = await rental_egress_guard.apply_rental_egress_guard(ssh, attempts=None)
    assert error is None
    assert len(_helper_calls(ssh)) == 5


def test_the_lock_wait_works_with_busybox_flock_which_has_no_w(tmp_path, monkeypatch):
    # the alpine helper's busybox flock rejects -w: the wait is timeout around a plain flock
    _bin_dir, state, env = _host(tmp_path, monkeypatch)
    real = subprocess.run(["sh", "-c", "command -v flock"], capture_output=True, text=True).stdout.strip()
    (_bin_dir / "flock").write_text(
        f'#!/bin/sh\ncase "$1" in -w) echo "flock: unrecognized option: w" >&2; exit 1;; esac\nexec {real} "$@"\n'
    )
    (_bin_dir / "flock").chmod(0o755)

    done = subprocess.run(
        ["sh", "-c", locked_script(link_local_drop_script("br-0123456789ab", []), "0")], env=env, capture_output=True, text=True
    )

    assert done.returncode == 0, done.stderr
    assert _jumps_and_rules(state)[0][0] in CHAINS


@pytest.mark.parametrize("absent", ["nsenter", "flock", "timeout"])
def test_one_missing_tool_alone_sends_the_executor_to_the_helper(tmp_path, monkeypatch, absent):
    # `command -v a b c` succeeds when only some exist: each tool is checked on its own
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "id").write_text('#!/bin/sh\n[ "$1" = -u ] && echo 0 || echo root\n')
    (bin_dir / "docker").write_text('#!/bin/sh\necho helper > "$STATE"\n')
    for name in ("nsenter", "flock", "timeout"):
        if name != absent:
            (bin_dir / name).write_text("#!/bin/sh\n")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    (tmp_path / "host" / "run").mkdir(parents=True)
    monkeypatch.setattr(rental_egress, "HOST_LOCK", str(tmp_path / "host" / "run" / "lock" / "apply.lock"))
    command = rental_egress_guard._helper("touch ran").replace("/usr/bin/docker", str(bin_dir / "docker"))
    env = {**os.environ, "PATH": str(bin_dir), "STATE": str(tmp_path / "state")}

    done = subprocess.run(["/bin/bash", "-c", command], env=env, capture_output=True, text=True, cwd=tmp_path)

    assert done.returncode == 0, done.stderr
    assert (tmp_path / "state").read_text().strip() == "helper" and not (tmp_path / "ran").exists()


@pytest.mark.parametrize("script", ["apply", "cleanup"])
def test_a_root_executor_whose_pid1_reaches_no_iptables_falls_back_to_the_helper(tmp_path, monkeypatch, script):
    # a writable private PID 1 root passes the directory check, but no iptables answers there (3): the helper decides
    bin_dir, state = tmp_path / "bin", tmp_path / "state"
    bin_dir.mkdir()
    state.mkdir()
    (bin_dir / "id").write_text('#!/bin/sh\n[ "$1" = -u ] && echo 0 || echo root\n')
    (bin_dir / "nsenter").write_text(_HOST_NSENTER_STUB.replace(
            'iptables*) exec "$@" ;;', 'iptables*) [ -n "$IN_HELPER" ] && exec "$@"; exit 127 ;;'  # not the host's root
        ))
    (bin_dir / "docker").write_text(
        '#!/bin/sh\necho run >> "$STATE/docker_run"\n'
        'while [ "$1" != "docker.io/library/alpine:3.19" ]; do shift; done; shift\nIN_HELPER=1 exec "$@"\n'
    )
    for name in ("iptables-nft", "iptables-legacy"):
        (bin_dir / name).write_text(_IPTABLES_STUB)
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    (state / "DOCKER-USER").write_text("RETURN\n")
    monkeypatch.setattr(rental_egress, "HOST_LOCK", str(tmp_path / "lock" / "apply.lock"))
    monkeypatch.setattr(rental_egress, "HOST_GENERATION", str(tmp_path / "lock" / "generation"))
    body = link_local_drop_script("br-0123456789ab", []) if script == "apply" else link_local_cleanup_script()
    command = rental_egress_guard._helper(body, "0").replace("/usr/bin/docker", str(bin_dir / "docker"))
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "STATE": str(state)}

    done = subprocess.run(["sh", "-c", command], env=env, capture_output=True, text=True)

    assert done.returncode == 0, done.stderr
    assert (state / "docker_run").read_text().split() == ["run"]
    if script == "apply":
        [(_, rules)] = _jumps_and_rules(state)
        assert rules == _drops("br-0123456789ab")


@pytest.mark.parametrize("script", ["apply", "cleanup"])
def test_an_old_releases_docker0_jump_is_detached(tmp_path, monkeypatch, script):
    """F-12: a host upgraded from a release with LIUM-RENTAL-EGRESS-A/B keeps no old jump, so an old docker0 drop does
    not outlive the last rental it guarded. Its chains are never read or flushed."""
    _bin, state, env = _host(tmp_path, monkeypatch)
    (state / "DOCKER-USER").write_text("LIUM-RENTAL-EGRESS-A\nRETURN\n")
    (state / "LIUM-RENTAL-EGRESS-A").write_text("-i docker0 -j DROP\n")
    body = link_local_drop_script("br-0123456789ab", []) if script == "apply" else link_local_cleanup_script()

    done = subprocess.run(["sh", "-c", body], env=env, capture_output=True, text=True)

    assert done.returncode == 0, done.stderr
    assert "LIUM-RENTAL-EGRESS-A" not in (state / "DOCKER-USER").read_text()
    assert (state / "LIUM-RENTAL-EGRESS-A").read_text() == "-i docker0 -j DROP\n"
    assert "old jump" not in done.stdout


def test_a_failed_generation_write_changes_no_rule_and_fails(tmp_path, monkeypatch):
    """F-8: a pre-start whose generation cannot be recorded (a full /run) must not apply rules an older inventory could
    later replace: it changes nothing and fails, so the pod is not started on an unrecorded rule set."""
    _bin, state, env = _host(tmp_path, monkeypatch)
    (tmp_path / "lock").mkdir()
    (tmp_path / "lock" / "generation.tmp").mkdir()  # the atomic write cannot happen
    before = (state / "DOCKER-USER").read_text()

    done = subprocess.run(
        ["sh", "-c", locked_script(link_local_drop_script("br-bbbbbbbbbbbb", []), "0")], env=env, capture_output=True, text=True
    )

    assert done.returncode == 4 and "rule generation not recorded" in done.stderr
    assert (state / "DOCKER-USER").read_text() == before
    # an older periodic run still reads generation 0 and may apply: nothing of the refused run's existed to erase
    assert not (tmp_path / "lock" / "generation").exists()


def test_a_root_executor_with_its_own_pid1_reads_and_writes_the_generation_through_the_helper(tmp_path, monkeypatch):
    """F-16: a root executor in a container without the host's PIDs passes every tool and directory check, and with the
    host network even reaches DOCKER-USER. Its PID 1 shares its mount namespace, so every call (the generation read and
    the apply) takes the helper and the host's one generation; a second guard applies, never stale."""
    bin_dir, state, env = _host(tmp_path, monkeypatch)
    (bin_dir / "id").write_text('#!/bin/sh\n[ "$1" = -u ] && echo 0 || echo root\n')
    (bin_dir / "readlink").write_text("#!/bin/sh\necho 'mnt:[4026531841]'\n")  # PID 1 in the executor's own namespace
    (bin_dir / "nsenter").write_text(_HOST_NSENTER_STUB)
    (bin_dir / "docker").write_text(
        '#!/bin/sh\necho run >> "$STATE/docker_run"\n'
        'while [ "$1" != "docker.io/library/alpine:3.19" ]; do shift; done; shift\nexec "$@"\n'
    )
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    mark = tmp_path / "dockerenv"
    mark.touch()
    monkeypatch.setattr(rental_egress, "CONTAINER_MARK", str(mark))

    def run(script, generation=None):
        command = rental_egress_guard._helper(script, generation).replace("/usr/bin/docker", str(bin_dir / "docker"))
        return subprocess.run(["sh", "-c", command], env=env, capture_output=True, text=True)

    read = f"cat {shlex.quote(rental_egress.HOST_GENERATION)} 2>/dev/null; :"
    for expected in ("0", "1"):
        generation = run(read).stdout.strip() or "0"
        assert generation == expected
        done = run(link_local_drop_script("br-0123456789ab", []), generation)
        assert done.returncode == 0, done.stderr
    assert (state / "docker_run").read_text().split() == ["run"] * 4


def _modelled_host(tmp_path, *, docker_user: bool, systemd: bool = True):
    """A modelled host: the iptables stub, a host root for the boot copy and a systemctl that records daemon-reloads."""
    bin_dir, state, root = tmp_path / "bin", tmp_path / "state", tmp_path / "root"
    for d in (bin_dir, state, root):
        d.mkdir()
    for name in ("iptables-nft", "iptables-legacy"):  # absent on the modelled host: plain iptables only
        (bin_dir / name).write_text("#!/bin/sh\nexit 127\n")
        (bin_dir / name).chmod(0o755)
    (bin_dir / "iptables").write_text(_IPTABLES_STUB)
    (bin_dir / "iptables").chmod(0o755)
    (bin_dir / "systemctl").write_text(
        '#!/bin/sh\ncase "$1 $3" in "show NeedDaemonReload") echo no ;; show*) echo loaded ;; '
        'daemon-reload*) echo x >> "$STATE/reloads" ;; esac\n'
    )
    (bin_dir / "systemctl").chmod(0o755)
    (state / "FORWARD").write_text("")
    if docker_user:
        (state / "DOCKER-USER").write_text("RETURN\n")
    if systemd:
        (root / "run" / "systemd" / "system").mkdir(parents=True)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "STATE": str(state)}
    return state, root, env


@pytest.mark.parametrize("docker_user", [False, True])
def test_forward_always_jumps_to_our_chain_whoever_made_docker_user(tmp_path, docker_user):
    """No DOCKER-USER chain: it is created. With no FORWARD jump to DOCKER-USER (restored by a host firewall, or left
    by a dockerd that does not manage iptables) FORWARD still jumps to our chain itself, so the rules never sit where
    no traffic passes; the jump to DOCKER-USER is put back behind ours, as main did, and kept single."""
    state, root, env = _modelled_host(tmp_path, docker_user=docker_user)
    script = link_local_drop_script("br-0123456789ab", [], str(root))

    for _ in range(2):  # a second run keeps the one jump
        done = subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
    [(_, rules)] = _jumps_and_rules(state)
    [ours, previous, docker_user] = (state / "FORWARD").read_text().split()
    assert previous in rental_egress._PREVIOUS_FORWARD_CHAINS
    assert (state / previous).read_text().splitlines() == rules
    assert ours in rental_egress.FORWARD_CHAINS and docker_user == "DOCKER-USER"
    assert (state / ours).read_text().splitlines() == rules
    assert rules == _drops("br-0123456789ab")


def test_the_boot_read_names_exactly_what_the_apply_left_out(tmp_path):
    # stand 2544-26: the read-back sees the boot copy the validator's own apply installs, read only
    state, root, env = _modelled_host(tmp_path, docker_user=True)
    bridges = ["br-0123456789ab", "docker0"]

    def boot_read(names=bridges) -> list[str]:
        done = subprocess.run(
            ["sh", "-c", rental_egress.boot_restore_read_script(names, str(root))], env=env, capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr
        return done.stdout.splitlines()

    assert boot_read() == [
        "boot restore not installed: boot rules not written",
        f"boot restore not installed: boot rules not written{rental_egress.FORWARD_COPY}",
    ]
    applied = subprocess.run(
        ["sh", "-c", link_local_drop_script(bridges[0], bridges[1:], str(root))], env=env, capture_output=True, text=True
    )
    assert applied.returncode == 0, applied.stderr
    reloads = (state / "reloads").read_text()
    assert boot_read() == []
    assert boot_read([*bridges, "br-fedcba987654"]) == [
        f"boot restore not installed: boot rules lack the {proto} drop of br-fedcba987654 to {cidr}{copy}"
        for copy, cidrs in (("", [LINK_LOCAL_CIDR]), (rental_egress.FORWARD_COPY, METADATA_CIDRS))
        for cidr in cidrs
        for proto in ("tcp", "udp")
    ]
    # stand 2544-26 at e855c68: one protocol's drop gone while the bridge is still named elsewhere is not installed
    boot = root / rental_egress_guard.BOOT_SCRIPT.lstrip("/")
    full = boot.read_text()
    boot.write_text(full.replace(rental_egress.drop_rule(bridges[0], "udp"), ""))
    assert boot_read() == [f"boot restore not installed: boot rules lack the udp drop of {bridges[0]} to {LINK_LOCAL_CIDR}"]
    # an older helper's rewrite of the shared first copy (link-local only) between the apply and this read: the
    # other ranges are the FORWARD copy's, which no older release writes, so the first copy is still installed
    older = full
    for bridge in bridges:
        for cidr in METADATA_CIDRS[1:]:
            for proto in ("tcp", "udp"):
                older = older.replace(rental_egress.drop_rule(bridge, proto, cidr), "")
    assert older != full
    boot.write_text(older)
    assert boot_read() == []
    # ...and the FORWARD copy without one of them is not
    other = METADATA_CIDRS[2]
    forward = root / rental_egress.BOOT_FORWARD_SCRIPT.lstrip("/")
    forward_full = forward.read_text()
    forward.write_text(forward_full.replace(rental_egress.drop_rule(bridges[0], "tcp", other), ""))
    assert boot_read() == [
        f"boot restore not installed: boot rules lack the tcp drop of {bridges[0]} to {other}{rental_egress.FORWARD_COPY}"
    ]
    forward.write_text(forward_full)
    boot.write_text(full)
    (root / rental_egress_guard.BOOT_DROPIN.lstrip("/")).unlink()
    assert boot_read() == ["boot restore not installed: drop-in not written"]
    assert (state / "reloads").read_text() == reloads  # nothing written or reloaded by the read


def test_the_rules_are_back_before_dockerd_starts_a_container_after_a_reboot(tmp_path):
    state, root, env = _modelled_host(tmp_path, docker_user=True)
    script = link_local_drop_script("br-0123456789ab", ["docker0"], str(root))

    for _ in range(2):
        done = subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
    dropin = (root / rental_egress_guard.BOOT_DROPIN.lstrip("/")).read_text()
    unit = (root / rental_egress_guard.BOOT_UNIT.lstrip("/")).read_text()
    name = rental_egress_guard.BOOT_UNIT.rsplit("/", 1)[1]
    # After= holds dockerd until the copy ends; Wants=, so a copy that gives up still lets Docker start
    assert f"ExecStart=/bin/sh {rental_egress_guard.BOOT_SCRIPT}" in unit.splitlines()
    assert {f"Wants={name}", f"After={name}"} <= set(dropin.splitlines())
    assert f"Requires={name}" not in dropin.splitlines()
    assert (state / "reloads").read_text().split() == ["x"]  # reloaded once, not on every apply

    # the reboot: no chain survives, dockerd has not run yet; the drop-in's script alone restores the rules
    for chain in [p for p in state.iterdir() if p.name not in ("FORWARD", "reloads")]:
        chain.unlink()
    (state / "FORWARD").write_text("")
    boot = root / rental_egress_guard.BOOT_SCRIPT.lstrip("/")
    restored = subprocess.run(["sh", str(boot)], env=env, capture_output=True, text=True)

    assert restored.returncode == 0, restored.stderr
    [(_, rules)] = _jumps_and_rules(state)
    [ours, docker_user] = (state / "FORWARD").read_text().split()
    assert ours in rental_egress.FORWARD_CHAINS and docker_user == "DOCKER-USER"
    assert (state / ours).read_text().splitlines() == rules
    assert rules == _drops("br-0123456789ab") + _drops("docker0")


def test_a_release_without_the_forward_guard_rewriting_the_boot_copy_never_takes_it_out_of_the_reboot(tmp_path):
    """sergej-bot review at d6c2af8: an older executor rewrites the first boot copy with rules that have no FORWARD
    guard. The FORWARD copy, under names such a release does not know, runs after it and puts the guard back."""
    state, root, env = _modelled_host(tmp_path, docker_user=True)
    applied = subprocess.run(
        ["sh", "-c", link_local_drop_script("br-0123456789ab", [], str(root))], env=env, capture_output=True, text=True
    )
    assert applied.returncode == 0, applied.stderr
    assert (state / "reloads").read_text().split() == ["x"]  # both copies installed with one reload
    first = rental_egress_guard.BOOT_UNIT.rsplit("/", 1)[1]
    name = rental_egress.BOOT_FORWARD_UNIT.rsplit("/", 1)[1]
    unit = (root / rental_egress.BOOT_FORWARD_UNIT.lstrip("/")).read_text().splitlines()
    assert f"ExecStart=/bin/sh {rental_egress.BOOT_FORWARD_SCRIPT}" in unit
    assert f"After={rental_egress_guard.BOOT_AFTER} {first}" in unit
    dropin = (root / rental_egress.BOOT_FORWARD_DROPIN.lstrip("/")).read_text().splitlines()
    assert {f"Wants={name}", f"After={name}"} <= set(dropin)

    (root / rental_egress_guard.BOOT_SCRIPT.lstrip("/")).write_text("exit 0\n")  # the older release's copy
    for chain in [p for p in state.iterdir() if p.name not in ("FORWARD", "reloads")]:
        chain.unlink()
    (state / "FORWARD").write_text("")
    for script in (rental_egress_guard.BOOT_SCRIPT, rental_egress.BOOT_FORWARD_SCRIPT):  # the units' order
        booted = subprocess.run(["sh", str(root / script.lstrip("/"))], env=env, capture_output=True, text=True)
        assert booted.returncode == 0, booted.stderr

    [ours, docker_user] = (state / "FORWARD").read_text().split()
    assert ours in rental_egress.FORWARD_CHAINS and docker_user == "DOCKER-USER"
    assert (state / ours).read_text().splitlines() == _drops("br-0123456789ab")


def test_a_stale_forward_copy_never_replaces_newer_rules_the_first_copy_put_back(tmp_path):
    """Review at 5f9767c: a release that knows only CHAINS rewrites the first boot copy with the bridges it guards now;
    the FORWARD copy, written earlier for fewer bridges, runs after it and rebuilds FORWARD's pair only."""
    state, root, env = _modelled_host(tmp_path, docker_user=True)
    first = root / rental_egress_guard.BOOT_SCRIPT.lstrip("/")
    newer = ["br-0123456789ab", "br-fedcba987654"]
    newer_copy = ""
    for bridges in (newer, newer[:1]):  # the later apply leaves the FORWARD copy with one bridge
        applied = subprocess.run(
            ["sh", "-c", link_local_drop_script(bridges[0], bridges[1:], str(root))], env=env, capture_output=True, text=True
        )
        assert applied.returncode == 0, applied.stderr
        newer_copy = newer_copy or first.read_text()  # stands in for the older release's rewrite with both bridges
    first.write_text(newer_copy)
    for chain in [p for p in state.iterdir() if p.name not in ("FORWARD", "reloads")]:
        chain.unlink()
    (state / "FORWARD").write_text("")
    for script in (rental_egress_guard.BOOT_SCRIPT, rental_egress.BOOT_FORWARD_SCRIPT):  # the units' order
        booted = subprocess.run(["sh", str(root / script.lstrip("/"))], env=env, capture_output=True, text=True)
        assert booted.returncode == 0, booted.stderr

    [(_, rules)] = _jumps_and_rules(state)
    assert rules == [rule for b in newer for rule in _drops(b)]


def test_the_boot_read_reports_a_forward_copy_without_the_forward_guard(tmp_path):
    state, root, env = _modelled_host(tmp_path, docker_user=True)
    bridge = "br-0123456789ab"
    applied = subprocess.run(["sh", "-c", link_local_drop_script(bridge, [], str(root))], env=env, capture_output=True, text=True)
    assert applied.returncode == 0, applied.stderr
    copy = root / rental_egress.BOOT_FORWARD_SCRIPT.lstrip("/")
    # the drops still named, but only in DOCKER-USER's chain
    copy.write_text("".join(f"$IPT -A $NEW {rule}\n" for rule in _drops(bridge)))

    read = subprocess.run(
        ["sh", "-c", rental_egress.boot_restore_read_script([bridge], str(root))], env=env, capture_output=True, text=True
    )

    assert read.returncode == 0, read.stderr
    assert read.stdout.splitlines() == [
        f"boot restore not installed: boot rules lack the {p} drop of {bridge} to {cidr}{rental_egress.FORWARD_COPY}"
        for cidr in METADATA_CIDRS
        for p in ("tcp", "udp")
    ]


def test_a_boot_copy_holds_the_docker_start_until_the_rules_are_back(tmp_path):
    """dockerd, which restarts rental containers on its own, does not start until the rules are back: a firewall write
    that fails for a while is tried again inside the one start, and Docker starts once the write succeeds."""
    state, root, env = _modelled_host(tmp_path, docker_user=True)
    applied = subprocess.run(
        ["sh", "-c", link_local_drop_script("br-0123456789ab", [], str(root))], env=env, capture_output=True, text=True
    )
    assert applied.returncode == 0, applied.stderr
    unit = (root / rental_egress_guard.BOOT_UNIT.lstrip("/")).read_text()
    # sergej-bot review at 90713e30: the start timeout ends a copy stuck in one call, after the script's own wait
    assert f"TimeoutStartSec={rental_egress_guard.BOOT_WAIT_SECONDS + 60}" in unit.splitlines()
    # a host firewall's start flushes the ruleset: the boot copy writes the rules after it, not in parallel
    assert f"After={rental_egress_guard.BOOT_AFTER}" in unit.splitlines()
    assert "firewalld.service" in rental_egress_guard.BOOT_AFTER.split()
    # sergej-bot review at 957d8e3: Docker's own start settings, the provider's included, are left as they are
    dropin = (root / rental_egress_guard.BOOT_DROPIN.lstrip("/")).read_text()
    assert dropin.splitlines()[0] == "[Unit]" and "[Service]" not in dropin and "Timeout" not in dropin

    # the reboot, with the firewall write failing for a while
    for chain in [p for p in state.iterdir() if p.name not in ("FORWARD", "reloads")]:
        chain.unlink()
    (state / "FORWARD").write_text("")
    iptables = tmp_path / "bin" / "iptables"
    working = iptables.read_text()
    iptables.write_text('#!/bin/sh\necho "write failed" >&2\nexit 4\n')
    boot = root / rental_egress_guard.BOOT_SCRIPT.lstrip("/")
    restoring = subprocess.Popen(["sh", str(boot)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            restoring.wait(timeout=2.5)  # still holding the start: neither failed nor passed without the rules
        iptables.write_text(working)
        assert restoring.wait(timeout=10) == 0
    finally:
        restoring.kill()
    [(_, rules)] = _jumps_and_rules(state)
    assert rules == _drops("br-0123456789ab")
    assert not (root / rental_egress_guard.BOOT_LATE.lstrip("/")).exists()


def test_a_boot_copy_that_cannot_put_the_rules_back_gives_up_and_the_next_apply_reports_it(tmp_path):
    """sergej-bot review at 90713e30: with no iptables after an OS update the copy never succeeds. It gives up after
    its wait, so Docker (Wants=) starts and the validator can reach the host; the mark it leaves is reported by the
    next apply that puts the rules back, and cleared."""
    state, root, env = _modelled_host(tmp_path, docker_user=True)
    script = link_local_drop_script("br-0123456789ab", [], str(root))
    assert subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True).returncode == 0
    iptables = tmp_path / "bin" / "iptables"
    working = iptables.read_text()
    iptables.write_text("#!/bin/sh\nexit 127\n")
    late = root / rental_egress_guard.BOOT_LATE.lstrip("/")

    gave_up = subprocess.run(
        ["sh", str(root / rental_egress_guard.BOOT_SCRIPT.lstrip("/"))],
        env={**env, "LIUM_EGRESS_BOOT_WAIT": "2"},
        capture_output=True,
        text=True,
        timeout=20,
    )

    assert gave_up.returncode != 0
    assert late.exists()
    iptables.write_text(working)
    reapplied = subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True)
    assert reapplied.returncode == 0, reapplied.stderr
    assert rental_egress_guard.BOOT_LATE_LINE in reapplied.stdout.splitlines()
    assert not late.exists()


def test_a_docker_start_after_the_last_rental_ended_restores_no_rules(tmp_path):
    """Cleanup leaves the boot copy a no-op under the same path the drop-in names, so a later Docker start puts back no
    rules of a rental that has ended."""
    state, root, env = _modelled_host(tmp_path, docker_user=True)
    applied = subprocess.run(
        ["sh", "-c", link_local_drop_script(None, ["docker0"], str(root))], env=env, capture_output=True, text=True
    )
    assert applied.returncode == 0, applied.stderr

    cleaned = subprocess.run(["sh", "-c", link_local_cleanup_script(str(root))], env=env, capture_output=True, text=True)
    assert cleaned.returncode == 0, cleaned.stderr
    for script in (rental_egress_guard.BOOT_SCRIPT, rental_egress.BOOT_FORWARD_SCRIPT):
        replayed = subprocess.run(["sh", str(root / script.lstrip("/"))], env=env, capture_output=True, text=True)
        assert replayed.returncode == 0, replayed.stderr

    assert not [rules for _, rules in _jumps_and_rules(state) if rules]
    assert not [c for c in rental_egress.FORWARD_CHAINS if (state / c).exists() and (state / c).read_text().strip()]
    assert (root / rental_egress_guard.BOOT_DROPIN.lstrip("/")).exists()


@pytest.mark.parametrize("host", ["no systemd", "read-only /etc/systemd/system"])
def test_a_host_without_a_systemd_docker_service_is_reported_not_failed(tmp_path, host):
    state, root, env = _modelled_host(tmp_path, docker_user=True, systemd=host != "no systemd")
    if host != "no systemd":  # e.g. NixOS: the unit directory is in the read-only store
        (root / "etc" / "systemd").mkdir(parents=True)
        (root / "etc" / "systemd" / "system").write_text("")  # a file, so mkdir -p fails even as root

    done = subprocess.run(
        ["sh", "-c", link_local_drop_script("br-0123456789ab", [], str(root))], env=env, capture_output=True, text=True
    )

    assert done.returncode == 0, done.stderr
    assert "boot restore not installed" in done.stdout
    [(_, rules)] = _jumps_and_rules(state)
    assert rules  # the runtime rules stay in force
    if host == "no systemd":
        assert not (root / "etc").exists()


def test_a_docker_service_state_that_cannot_be_read_is_not_taken_for_no_docker_service(tmp_path):
    # sergej-bot review at 957d8e3: a failed systemctl query must not pass as "no systemd docker.service", which a pod
    # start accepts; it is reported as not installed, so the pod start refuses
    state, root, env = _modelled_host(tmp_path, docker_user=True)
    (tmp_path / "bin" / "systemctl").write_text("#!/bin/sh\nexit 1\n")

    done = subprocess.run(
        ["sh", "-c", link_local_drop_script("br-0123456789ab", [], str(root))], env=env, capture_output=True, text=True
    )

    assert done.returncode == 0, done.stderr
    assert "boot restore not installed: docker.service state not read" in done.stdout.splitlines()
    assert rental_egress_guard.NO_BOOT_UNIT not in done.stdout


@pytest.mark.asyncio
@pytest.mark.parametrize("on_host", [True, False])
async def test_the_pre_start_guard_requires_the_pods_own_bridge_in_the_applied_rules(on_host):
    # gateway review at 129a43b: a same-name bridge without the pod label is not in the labelled list, so an apply
    # covering only the template must not pass the start; the pod's bridge is inventoried by its ID, or refused
    nets = f"{LEGACY_NET_ID} bridge <no value>" if on_host else ""
    ssh = _ssh(labelled="", legacy_nets=nets, legacy_nets_rc=0 if on_host else 1, legacy_nets_stderr=ABSENT_NETWORK)

    guarded, error = await rental_egress_guard.apply_rental_egress_guard(
        ssh, attempts=None, required_network_id=LEGACY_NET_ID
    )

    if on_host:
        assert error is None and guarded["legacy_bridges"] == [f"br-{LEGACY_NET_ID[:12]}"]
        [helper] = _helper_calls(ssh)
        assert f"br-{LEGACY_NET_ID[:12]}; do" in helper
    else:
        assert error == f"the pod's bridge {LEGACY_NET_ID[:12]} is not in the applied rules"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "boot_line, required, refused",
    [
        ("boot restore not installed: directories not created", True, True),
        ("boot restore not installed: docker.service drop-in not loaded", True, True),
        ("boot restore not installed: docker.service state not read", True, True),
        (rental_egress_guard.NO_BOOT_UNIT, True, False),
        ("boot restore not installed: directories not created", False, False),
    ],
)
async def test_a_pod_start_is_refused_where_the_boot_copy_is_not_installed(boot_line, required, refused):
    """Docker restarts a started pod at boot by itself: a pod start on a host whose systemd Docker could not take the
    boot copy is refused. The periodic run, which starts nothing, only reports it."""
    nets = f"{LEGACY_NET_ID} bridge <no value>"
    ssh = _ssh(labelled="", legacy_nets=nets, helper_stdout=boot_line + "\n")

    guarded, error = await rental_egress_guard.apply_rental_egress_guard(
        ssh, attempts=None, required_network_id=LEGACY_NET_ID if required else None
    )

    assert error == (boot_line if refused else None)


def test_a_failed_daemon_reload_is_retried_by_the_next_run_although_the_drop_in_is_unchanged(tmp_path):
    # gateway review at 129a43b: the first run moved the drop-in in place but its reload failed; the next run sees the
    # same bytes and must still reload while systemd says NeedDaemonReload=yes, or a Docker restart skips the rules
    state, root, env = _modelled_host(tmp_path, docker_user=True)
    dropin = root / rental_egress_guard.BOOT_DROPIN.lstrip("/")
    unit = root / rental_egress_guard.BOOT_UNIT.lstrip("/")
    (tmp_path / "bin" / "systemctl").write_text(
        "#!/bin/sh\n"
        'case "$1 $3" in\n'
        '  "show LoadState") echo loaded ;;\n'
        f'  "show NeedDaemonReload") cat {dropin} {unit} | cmp -s - "$STATE/loaded" && echo no || echo yes ;;\n'
        '  "daemon-reload ") [ -e "$STATE/reload_fails" ] && exit 1; '
        f'cat {dropin} {unit} > "$STATE/loaded"; echo x >> "$STATE/reloads" ;;\n'
        "esac\n"
    )
    (state / "reload_fails").touch()
    script = link_local_drop_script("br-0123456789ab", [], str(root))

    first = subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True)
    assert first.returncode == 0 and "docker.service drop-in not loaded" in first.stdout
    (state / "reload_fails").unlink()
    for _ in range(2):
        again = subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True)
        assert again.returncode == 0 and "boot restore not installed" not in again.stdout

    assert (state / "loaded").read_text() == dropin.read_text() + unit.read_text()
    assert (state / "reloads").read_text().split() == ["x"]  # reloaded once loaded, not on every apply


# the host's dockerd for the reservation tests: networks are files in $STATE/nets (name per ID), containers' networks
# lines in $STATE/ps
_RESERVE_DOCKER_STUB = r"""#!/bin/sh
case "$1 $2" in
  "network ls") ls "$STATE/nets" ;;
  "network inspect") cat "$STATE/nets/$5" ;;
  "network rm") rm "$STATE/nets/$3" && echo "$3" >> "$STATE/removed" ;;
  "ps -aq")
    shift 2
    for f in "$@"; do case "$f" in network=*) grep -qxF "${f#network=}" "$STATE/ps" 2>/dev/null && echo cid ;; esac; done
    exit 0 ;;
esac
"""


def test_a_bridge_another_process_reserved_is_never_reaped_until_its_holder_releases_it(tmp_path, monkeypatch):
    # gateway review at 129a43b: two executor registrations share one dockerd, each create in its own validator process.
    # Process A reserved its bridge and has no container on it yet (a long pull); process B's reaper, under the same
    # host lock, must keep it, so A's start neither fails on a lost bridge nor is blamed on the provider
    bin_dir, state, env = _host(tmp_path, monkeypatch)
    (bin_dir / "docker").write_text(_RESERVE_DOCKER_STUB)
    (bin_dir / "docker").chmod(0o755)
    nets = state / "nets"
    nets.mkdir()
    bridge = {name: f"{rental_egress_guard.RENTAL_NETWORK_NAME}-{name}" for name in ("pod_a", "pod_b", "pod_ended", "pod_stopped")}
    (nets / "ccc").write_text(bridge["pod_ended"] + "\n")
    (nets / "ddd").write_text(bridge["pod_stopped"] + "\n")
    (state / "ps").write_text(bridge["pod_stopped"] + "\n")  # a stopped pod's container still names its bridge

    def process(script):  # each in its own shell, as each validator process runs its own SSH command
        done = subprocess.run(["sh", "-c", locked_script(script)], env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr

    # A reserves, then ensures its bridge (the reservation comes first); B does the same while A has no container yet
    process(rental_egress_guard.reserve_pod_bridge_script(bridge["pod_a"], "tokA"))
    (nets / "aaa").write_text(bridge["pod_a"] + "\n")
    process(rental_egress_guard.reserve_pod_bridge_script(bridge["pod_b"], "tokB"))
    (nets / "bbb").write_text(bridge["pod_b"] + "\n")

    assert (state / "removed").read_text().split() == ["ccc"]  # only the ended rental's bridge
    process(rental_egress_guard.release_pod_bridge_script(bridge["pod_a"], "tokA"))
    process(rental_egress_guard.reserve_pod_bridge_script(bridge["pod_b"], "tokB2"))
    assert (state / "removed").read_text().split() == ["ccc", "aaa"]  # released and never used: reaped then
    assert sorted(p.name for p in nets.iterdir()) == ["bbb", "ddd"]


def test_a_reservation_its_holder_stopped_renewing_expires_and_its_unused_bridge_is_reaped(tmp_path, monkeypatch):
    # gateway review at 98b4318: a validator restart between reserve and release leaves the token behind; it must not
    # keep the bridge until a reboot. A renewed reservation keeps its bridge; an expired one is dropped, then reaped
    import os
    import time

    bin_dir, state, env = _host(tmp_path, monkeypatch)
    (bin_dir / "docker").write_text(_RESERVE_DOCKER_STUB)
    (bin_dir / "docker").chmod(0o755)
    nets = state / "nets"
    nets.mkdir()
    bridge = {name: f"{rental_egress_guard.RENTAL_NETWORK_NAME}-{name}" for name in ("pod_gone", "pod_live", "pod_new")}

    def process(script):
        done = subprocess.run(["sh", "-c", locked_script(script)], env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr

    process(rental_egress_guard.reserve_pod_bridge_script(bridge["pod_gone"], "tokG"))
    (nets / "ggg").write_text(bridge["pod_gone"] + "\n")
    process(rental_egress_guard.reserve_pod_bridge_script(bridge["pod_live"], "tokL"))
    (nets / "lll").write_text(bridge["pod_live"] + "\n")
    stale = time.time() - (rental_egress_guard.BRIDGE_RESERVATION_TTL_MINUTES + 1) * 60
    reservations = sorted(p for p in (tmp_path).rglob("*.tok*"))
    for path in reservations:
        os.utime(path, (stale, stale))
    process(rental_egress_guard.renew_pod_bridge_script(bridge["pod_live"], "tokL"))  # the live holder renews

    process(rental_egress_guard.reserve_pod_bridge_script(bridge["pod_new"], "tokN"))

    assert (state / "removed").read_text().split() == ["ggg"]
    assert sorted(p.name for p in nets.iterdir()) == ["lll"]


def test_a_release_that_cannot_remove_its_reservation_fails(tmp_path):
    script = rental_egress_guard.release_pod_bridge_script("net", "tok")
    assert subprocess.run(["sh", "-c", script.replace("rm -f", "false")]).returncode != 0


@pytest.mark.parametrize("failing", ["unit", "docker"])
def test_a_reload_query_that_fails_never_passes_for_loaded(tmp_path, failing):
    # gateway review at 98b4318: same bytes on disk, an earlier reload failed, and a NeedDaemonReload query now fails
    # with no output. That empty answer must not skip the reload: the run reloads, or reports the drop-in not loaded
    state, root, env = _modelled_host(tmp_path, docker_user=True)
    name = rental_egress_guard.BOOT_UNIT.rsplit("/", 1)[1]
    query = name if failing == "unit" else "docker.service"
    (tmp_path / "bin" / "systemctl").write_text(
        "#!/bin/sh\n"
        f'[ "$3" = NeedDaemonReload ] && [ "$5" = {query} ] && [ -e "$STATE/query_fails" ] && exit 1\n'
        'case "$1 $3" in\n'
        '  "show LoadState") echo loaded ;;\n'
        '  "show NeedDaemonReload") echo no ;;\n'
        '  "daemon-reload ") [ -e "$STATE/reload_fails" ] && exit 1; echo x >> "$STATE/reloads" ;;\n'
        "esac\n"
    )
    script = link_local_drop_script("br-0123456789ab", [], str(root))
    assert subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True).returncode == 0
    (state / "query_fails").touch()
    (state / "reload_fails").touch()

    again = subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True)

    assert again.returncode == 0 and "docker.service drop-in not loaded" in again.stdout


# An iptables that crashes on -I: "segv" the way a crashing binary does (the step's own status), "shell" by killing the
# shell that runs the steps, the way an "exit 139" with no stderr reaches the validator.
_CRASH_STUB = r"""#!/bin/sh
case "$1" in
  --version) echo "iptables v1.8.7 (nf_tables)" ;;
  -C|-D) exit 1 ;;
  -I) [ "$2" = FORWARD ] && exit 0; [ "$CRASH" = shell ] && kill -SEGV $PPID; kill -SEGV $$ ;;
esac
exit 0
"""


@pytest.mark.parametrize("crash", ["segv", "shell"])
def test_a_crash_names_the_failing_step_its_status_and_the_iptables_build(tmp_path, monkeypatch, crash):
    _state, _lock, env = _probe(tmp_path, monkeypatch)
    for name in ("iptables-nft", "iptables-legacy"):
        (tmp_path / "bin" / name).write_text(_CRASH_STUB)
    command = helper_command(link_local_drop_script("br-0123456789ab", []))

    done = subprocess.run(["sh", "-c", command], env={**env, "CRASH": crash}, capture_output=True, text=True)
    error = rental_egress_guard._error(SimpleNamespace(exit_status=done.returncode, stderr=done.stderr))

    if crash == "segv":
        assert done.returncode == 4
        assert error.startswith("step swap (exit 4): ") and "exit 139 (iptables v1.8.7 (nf_tables))" in error, error
    else:
        assert done.returncode == 139
        assert error.startswith("step swap (exit 139, signal 11)"), error
        assert "helper shell ended by signal 11" in error


def test_a_killed_helper_container_is_reported():
    command = rental_egress_guard._reporting_exit("sh -c 'kill -SEGV $$'", "helper container")

    done = subprocess.run(["sh", "-c", command], capture_output=True, text=True)

    assert done.returncode == 139 and "helper container ended by signal 11" in done.stderr


def test_the_shared_helper_image_is_the_validators():
    # the executor's apply and the validator's fall back to the same image the validator already pulls on every node
    from core.docker_utils import ALPINE_HELPER_IMAGE

    assert rental_egress.ALPINE_HELPER_IMAGE == ALPINE_HELPER_IMAGE
    assert rental_egress.NON_ROOT_HELPER.endswith(f" {ALPINE_HELPER_IMAGE}")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "read, expected",
    [
        (({"bridge": "br-t", "legacy_bridges": ["br-pod"], "missing": []}, None), None),
        (({"bridge": "br-t", "legacy_bridges": ["br-pod"], "missing": ["br-pod"]}, None), "rental egress rules missing on br-pod"),
        ((None, None), "the pod's bridge pod-network- is not in the read rules"),
        ((None, "DOCKER-USER chain not found"), "DOCKER-USER chain not found"),
        # stand 2544-26: a pod Docker restarts at boot is not started where the boot copy is not in place
        (
            ({"bridge": "br-t", "legacy_bridges": [], "missing": [], "boot": ["boot restore not installed: drop-in not written"]}, None),
            "boot restore not installed: drop-in not written",
        ),
        (({"bridge": "br-t", "legacy_bridges": [], "missing": [], "boot": [rental_egress.NO_BOOT_UNIT]}, None), None),
    ],
)
async def test_the_pre_start_read_back_passes_only_a_full_read_naming_the_pods_bridge(monkeypatch, read, expected):
    # DAH-6855: on an executor that writes its own rules the validator reads them back before a pod starts, never writes
    seen = {}

    async def verify_rules(run, bridges=None, required_network_id=None):
        seen["required"] = required_network_id
        return read

    monkeypatch.setattr(rental_egress, "verify_rules", verify_rules)
    _, error = await rental_egress_guard.read_back_rental_egress(SimpleNamespace(), "pod-network-id")
    assert error == expected
    assert seen["required"] == "pod-network-id"


def test_last_rental_cleanup_after_upgrade_retires_previous_forward_state(tmp_path):
    state, root, env = _modelled_host(tmp_path, docker_user=True)
    old_boot = root / "etc/lium/rental-egress-forward-boot.sh"
    old_boot.parent.mkdir(parents=True, exist_ok=True)
    old_boot.write_text("exit 42\n")  # sentinel for a stale boot action
    old = ("LIUM-EGRESS-FWD-A", "LIUM-EGRESS-FWD-B")
    for chain in old:
        (state / chain).write_text("-i docker0 -j DROP\n")
    (state / "FORWARD").write_text(f"{old[0]}\n{old[1]}\nDOCKER-USER\n")

    subprocess.run(["sh", "-c", link_local_cleanup_script(str(root))], env=env, check=True)

    assert (state / "FORWARD").read_text().splitlines() == ["DOCKER-USER"]
    assert not any((state / chain).exists() for chain in old)
    subprocess.run(["sh", str(old_boot)], env=env, check=True)


def _check_compatibility_restore(state, old_boot, env):
    # The compatibility script reads primary jump names, but must leave their rules intact.
    def primary_rules():
        return {c: (state / c).read_bytes() for c in rental_egress.FORWARD_CHAINS if (state / c).exists()}

    before = primary_rules()
    subprocess.run(["sh", str(old_boot)], env=env, check=True)
    assert primary_rules() == before


def test_upgrade_retires_previous_state_when_rental_networks_remain(tmp_path):
    state, root, env = _modelled_host(tmp_path, docker_user=True)
    old_boot = root / "etc/lium/rental-egress-forward-boot.sh"
    old_boot.parent.mkdir(parents=True, exist_ok=True)
    old_boot.write_text("exit 42\n")
    old = "LIUM-EGRESS-FWD-A"
    (state / old).write_text("\n".join(_drops("docker0")) + "\n")
    (state / "FORWARD").write_text(f"{old}\nDOCKER-USER\n")
    assert _verdict(state, "docker0") == "DROP"

    template, pod = "br-0123456789ab", "br-aaaaaaaaaaaa"
    script = link_local_drop_script(template, [pod], str(root), counted=[pod])
    subprocess.run(["sh", "-c", script], env=env, check=True)
    assert _verdict(state, "docker0") is None
    assert _verdict(state, template) == _verdict(state, pod) == "DROP"

    # Validators still reading the original unit must see current bridges, including on a fresh install.
    assert all(chain in old_boot.read_text() for chain in rental_egress._PREVIOUS_FORWARD_CHAINS)
    _check_compatibility_restore(state, old_boot, env)
    assert (root / "etc/systemd/system/lium-rental-egress-forward-boot.service").is_file()
    assert (root / "etc/systemd/system/docker.service.d/lium-rental-egress-forward.conf").is_file()

    for chain in state.iterdir():
        if chain.name.startswith("LIUM-"):
            chain.unlink()
    (state / "FORWARD").write_text("DOCKER-USER\n")
    (state / "DOCKER-USER").write_text("RETURN\n")
    current = [root / path.lstrip("/") for path in (rental_egress.BOOT_SCRIPT, rental_egress.BOOT_FORWARD_SCRIPT)]
    for path in (old_boot, *current):
        subprocess.run(["sh", str(path)], env=env, check=True)
    assert _verdict(state, "docker0") is None
    assert _verdict(state, template) == _verdict(state, pod) == "DROP"


def test_upgrade_keeps_previous_boot_copy_when_install_fails(tmp_path):
    state, root, env = _modelled_host(tmp_path, docker_user=True)
    old_boot = root / "etc/lium/rental-egress-forward-boot.sh"
    old_boot.parent.mkdir(parents=True, exist_ok=True)
    old_boot.write_text("exit 42\n")
    (root / (rental_egress.BOOT_FORWARD_SCRIPT.lstrip("/") + ".tmp")).mkdir()
    script = link_local_drop_script("br-0123456789ab", [], str(root))
    result = subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True, check=True)
    assert "boot restore not installed" in result.stdout
    assert old_boot.read_text() == "exit 42\n"
    assert _verdict(state, "br-0123456789ab") == "DROP"


def test_old_reader_sees_current_drops_and_stale_boot_is_replaced(tmp_path):
    state, root, env = _modelled_host(tmp_path, docker_user=True)
    old_boot = root / "etc/lium/rental-egress-forward-boot.sh"
    old_boot.parent.mkdir(parents=True, exist_ok=True)
    old_boot.write_text("exit 42\n")
    old_boot.with_suffix(".sh.tmp").mkdir()
    bridge = "br-0123456789ab"
    (state / "FORWARD").write_text(f"ACCEPT -i {bridge}\nDOCKER-USER\n")
    subprocess.run(["sh", "-c", link_local_drop_script(bridge, [], str(root))], env=env, check=True)
    assert all(chain in old_boot.read_text() for chain in rental_egress._PREVIOUS_FORWARD_CHAINS)
    _check_compatibility_restore(state, old_boot, env)
    ahead = (state / "FORWARD").read_text().split("ACCEPT")[0].splitlines()
    previous = next(chain for chain in ahead if chain in rental_egress._PREVIOUS_FORWARD_CHAINS)
    assert set(_drops(bridge)) <= set((state / previous).read_text().splitlines())


def test_compatibility_boot_alone_precedes_accept(tmp_path):
    state, root, env = _modelled_host(tmp_path, docker_user=True)
    bridge = "br-0123456789ab"
    subprocess.run(["sh", "-c", link_local_drop_script(bridge, [], str(root))], env=env, check=True)
    (state / "FORWARD").write_text(f"ACCEPT -i {bridge}\nDOCKER-USER\n")
    subprocess.run(["sh", str(root / rental_egress._PREVIOUS_FORWARD_BOOT.lstrip("/"))], env=env, check=True)
    assert _verdict(state, bridge) == "DROP"


def test_forward_boot_copies_stay_current_when_primary_write_fails(tmp_path):
    state, root, env = _modelled_host(tmp_path, docker_user=True)
    template, pod = "br-0123456789ab", "br-bbbbbbbbbbbb"
    subprocess.run(["sh", "-c", link_local_drop_script(template, [], str(root))], env=env, check=True)
    stale = (root / "etc/lium/rental-egress-forward-boot.sh").read_bytes()
    (root / (rental_egress.BOOT_SCRIPT.lstrip("/") + ".tmp")).mkdir()
    result = subprocess.run(
        ["sh", "-c", link_local_drop_script(template, [pod], str(root))], env=env, capture_output=True, text=True, check=True
    )
    assert "boot restore not installed: boot rules not written" in result.stdout
    forward = root / rental_egress.BOOT_FORWARD_SCRIPT.lstrip("/")
    previous = root / "etc/lium/rental-egress-forward-boot.sh"
    assert pod in previous.read_text()
    assert all(chain in previous.read_text() for chain in rental_egress._PREVIOUS_FORWARD_CHAINS)
    for chain in state.glob("LIUM-*"):
        chain.unlink()
    (state / "FORWARD").write_text("DOCKER-USER\n")
    (state / "DOCKER-USER").write_text("RETURN\n")
    previous.write_bytes(stale)
    for path in (forward, previous):
        subprocess.run(["sh", str(path)], env=env, check=True)
        assert _verdict(state, pod) == "DROP"
        first = (state / "FORWARD").read_text().split()[0]
        assert first in rental_egress.FORWARD_CHAINS
        assert set(_drops(pod)) <= set((state / first).read_text().splitlines())


@pytest.mark.asyncio
@pytest.mark.parametrize("capable", [True, False], ids=["executor-applies", "older-executor"])
async def test_a_create_refused_on_a_confirmed_miss_keeps_the_node_off_the_rent_list_until_the_rules_read_back(
    context_factory, monkeypatch, capable
):
    # DAH-8207: the create's confirmed miss is held as the guard's own, so the node's next cycle reports it (no probe
    # hold, no score penalty), whichever process refused the create and after this guard already read the node; the
    # guard's own write and read right after it never clear it, a clean read does
    from helpers import build_services

    if capable:
        _capable(monkeypatch)
    services = build_services()
    present = f"-N {CHAINS[0]}\n" + _listed(CHAINS[0], "br-0123456789ab")
    check = RentalEgressGuardCheck(on_completion=False)
    first = await check.run(context_factory(ssh=_ssh(helper_stdout=present), services=services))
    ctx = context_factory(ssh=_ssh(), services=services)
    key = (ctx.miner_hotkey, ctx.executor.uuid, ctx.executor.address, ctx.executor.ssh_port)
    read = {"bridge": "br-0123456789ab", "legacy_bridges": [], "missing": ["br-0123456789ab"]}
    await rental_egress_guard.hold_create_miss(services.redis, key, read)  # the create's process, not this guard's

    # the executor's rules still missing; the guard's own repair (an older executor's write) would read clean after it
    stdout = ["", "", present] if capable else ["", ""]
    still_ssh = _ssh(helper_stdout=stdout)
    still = await check.run(context_factory(ssh=still_ssh, services=services))
    back = await check.run(context_factory(ssh=_ssh(helper_stdout=present), services=services))

    assert [_reported(r) for r in (first, still, back)] == [[], _missing_codes(), []]
    # the running rentals still get the validator's write while the node stays held
    assert any("$IPT -F $NEW" in c for c in _helper_calls(still_ssh))
    assert check._missing == {}
    assert await services.redis.get(rental_egress_guard._missing_redis_key(key)) is None
