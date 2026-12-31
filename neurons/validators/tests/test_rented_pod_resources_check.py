"""DAH-4564 — RentedPodResourcesCheck: a host script that `docker update`s a renter's pod onto fewer
cores or a smaller quota fails; a raised oom_score_adj is recorded, never
failed; an inability to measure never fails."""

from __future__ import annotations

import json
import subprocess
import tracemalloc
from types import SimpleNamespace
from unittest.mock import ANY, patch

import asyncssh
import pytest
from neurons.validators.src.services.task.checks.rented_pod_resources import (
    _INIT_READ_SCRIPT,
    RentedPodResourcesCheck,
    _inspected,
    _numa_memory,
    host_ram_outside_pods,
    pod_verdict_updates,
)
from neurons.validators.src.services.task.messages import RentedPodResourcesMessages as Msg
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse, RentedPod
from services.const import RENTAL_CPU_COUNT_LABEL, RENTAL_MEMORY_GB_LABEL
from services.rental_docker_sdk import RENTAL_CREATE_TOKEN_LABEL

from tests.helpers import build_state

SETTINGS = "neurons.validators.src.services.task.checks.rented_pod_resources.settings"


GIB = 2**30
MEMSWAP_ONE_BYTE = 16 * GIB + 1  # how a rental is created without swap
# a 4-node host, about 62 GiB of RAM per NUMA node (kB)
FOUR_NODES = "0:65000000,1:65000000,2:65000000,3:65000000,"


def _container(
    cpuset="", nano=8_000_000_000, oom=500, label="8", quota=0, period=0, memory=16 * GIB, memswap=16 * GIB,
    memory_label=None,
):
    labels = {
        **({RENTAL_CPU_COUNT_LABEL: label} if label else {}),
        # as the create writes it: bound to the create token of the same container
        **({RENTAL_MEMORY_GB_LABEL: f"{memory_label}:tok", RENTAL_CREATE_TOKEN_LABEL: "tok"} if memory_label else {}),
    }
    return {
        "memswap": memswap,
        "name": "/pod_1",
        "cpuset": cpuset,
        "nano": nano,
        "quota": quota,
        "period": period,
        "oom": oom,
        "memory": memory,
        "pid": 4242,
        "labels": labels or None,
    }


def _ssh(
    container=None, init_oom=500, raise_exc=None, cgroup_cpuset="", cpu_max="", proc_err="", runtime_fault="1",
    mems="", memory_max="", nodes="", swap_max="",
):
    async def run(cmd, *args, **kwargs):
        if raise_exc is not None:
            raise raise_exc
        if cmd.startswith("/usr/bin/docker inspect"):
            out = json.dumps(container) if container else ""
            return SimpleNamespace(exit_status=0 if container else 1, stdout=out, stderr="")
        return SimpleNamespace(
            exit_status=0,
            stdout=(
                f"4242|{init_oom}|{cgroup_cpuset}|{cpu_max}|{runtime_fault}|{mems}|{memory_max}|{nodes}|{swap_max}"
                f"|{proc_err}\n"
            ),
            stderr="",
        )

    return SimpleNamespace(run=run)


def _ctx(context_factory, ssh, host_memory=None):
    rented = RentedExecutorsResponse(
        executors={
            "executor-123": RentedExecutor(
                miner_hotkey="miner-hotkey",
                executor_ip_address="127.0.0.1",
                executor_ip_port="22",
                pods=[RentedPod(pod_id="1", container_name="pod_1", status="RUNNING")],
            )
        }
    )
    specs = {"cpu": {"count": 64}, **({"host_memory": host_memory} if host_memory else {})}
    state = build_state(specs=specs, rented_data=rented)
    return context_factory(state=state, ssh=ssh)


async def _run(ctx, swap_scored=True, host_ram_scored=True, memory_scored=True):
    with patch(SETTINGS) as s:
        s.RENTED_POD_RESOURCES_CHECK_ENABLED = True
        s.RENTED_POD_SWAP_SCORE_ENABLED = swap_scored
        s.RENTED_POD_MEMORY_SCORE_ENABLED = memory_scored
        s.HOST_RAM_TAKEN_SCORE_ENABLED = host_ram_scored
        s.DRY_RUN = False
        return await RentedPodResourcesCheck().run(ctx)


def _findings(result):
    return result.event.what_we_saw["pods"][0]["findings"]


@pytest.mark.asyncio
async def test_clean_pod_passes(context_factory):
    result = await _run(_ctx(context_factory, _ssh(_container())))
    assert result.passed is True
    assert result.event.reason_code == Msg.RESOURCES_OK.reason
    assert _findings(result) == []


@pytest.mark.asyncio
async def test_pinned_cpuset_fails_and_zeroes_the_score(context_factory):
    # executor_protect.sh: 8 cores rented, pinned to 6 of them
    result = await _run(_ctx(context_factory, _ssh(_container(cpuset="2-7"))))
    assert result.event.reason_code == Msg.RESOURCES_REDUCED.reason
    assert _findings(result) == ["cpuset_pinned"]
    assert result.passed is False
    assert result.updates == {"rented_pod_resources_passed": False, "state": ANY}
    assert result.updates["state"].rented_pod_faults == {"1": []}


@pytest.mark.asyncio
async def test_cpuset_covering_the_entitlement_is_not_pinned(context_factory):
    result = await _run(_ctx(context_factory, _ssh(_container(cpuset="0-7"))))
    assert result.passed is True


@pytest.mark.asyncio
async def test_cpuset_without_label_or_quota_is_judged_against_host_cpus(context_factory):
    result = await _run(
        _ctx(context_factory, _ssh(_container(cpuset="0-31", nano=0, label=None)))
    )
    assert _findings(result) == ["cpuset_pinned"]


@pytest.mark.asyncio
async def test_reduced_nano_cpus_fails(context_factory):
    result = await _run(_ctx(context_factory, _ssh(_container(nano=4_000_000_000))))
    assert result.passed is False
    assert _findings(result) == ["cpu_quota_reduced"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "memory, mems, memory_max, findings",
    [
        # created with 220 GiB on a whole host; nothing changed
        (220 * GIB, "0-3", "max", []),
        # `docker update --memory=60GiB --cpuset-mems=3` right after the create
        (60 * GIB, "3", "max", ["memory_reduced"]),
        # the limit left alone, the pod's memory pinned to one NUMA node: that node's RAM is all it can use
        (220 * GIB, "3", "max", ["memory_reduced"]),
        # memory.max written into the cgroup directly, HostConfig untouched
        (220 * GIB, "0-3", f";{60 * GIB};max", ["memory_reduced"]),
        # a little kept back stays inside the 95% floor
        (210 * GIB, "0-3", "max", []),
    ],
)
async def test_memory_cut_below_the_deployment_fails(context_factory, memory, mems, memory_max, findings):
    container = _container(memory=memory, memory_label="220")
    ssh = _ssh(container, mems=mems, memory_max=memory_max, nodes=FOUR_NODES)
    result = await _run(_ctx(context_factory, ssh))
    assert _findings(result) == findings
    assert result.passed is (not findings)


def test_a_huge_host_mems_range_is_not_expanded():
    tracemalloc.start()
    try:
        assert _numa_memory("0-3000000", FOUR_NODES) is None
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2**20
    assert _numa_memory("0-99999999999", FOUR_NODES) is None
    assert _numa_memory("1-2", FOUR_NODES) == 2 * 65000000 * 1024


@pytest.mark.asyncio
async def test_memory_of_a_pod_created_before_the_label_is_not_judged(context_factory):
    ssh = _ssh(_container(memory=60 * GIB), mems="3", memory_max="max", nodes=FOUR_NODES)
    result = await _run(_ctx(context_factory, ssh))
    assert _findings(result) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "labels",
    [
        # an image LABEL on a pod created before the validator wrote the label: no token, or not this create's token
        {RENTAL_MEMORY_GB_LABEL: "100000"},
        {RENTAL_MEMORY_GB_LABEL: "100000", RENTAL_CREATE_TOKEN_LABEL: "tok"},
        {RENTAL_MEMORY_GB_LABEL: "100000:forged", RENTAL_CREATE_TOKEN_LABEL: "tok"},
        {RENTAL_MEMORY_GB_LABEL: "100000:forged"},
        {RENTAL_MEMORY_GB_LABEL: "100000:"},
    ],
)
async def test_a_memory_label_that_came_from_the_image_is_not_judged(context_factory, labels):
    container = {**_container(memory=GIB), "labels": labels}
    result = await _run(_ctx(context_factory, _ssh(container, mems="0-3", memory_max="max", nodes=FOUR_NODES)))
    assert _findings(result) == []
    assert result.event.what_we_saw["pods"][0]["deployed_memory_gb"] is None


def _init_read(tmp_path, cgroup: str, files: dict[str, str]) -> list[str]:
    """Run the real init read script for PID 7 against a fake /proc and cgroup v2 tree; its fields."""
    (tmp_path / "proc/7").mkdir(parents=True)
    (tmp_path / "proc/7/cgroup").write_text(f"0::{cgroup}\n")
    for path, text in {"cgroup.controllers": "", **files}.items():
        target = tmp_path / "cg" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text + "\n")
    script = _INIT_READ_SCRIPT.format(pids="7")
    script = script.replace("/sys/fs/cgroup", f"{tmp_path}/cg").replace("/proc/$p/cgroup", f"{tmp_path}/proc/$p/cgroup")
    out = subprocess.run(["sh", "-c", script], capture_output=True, text=True, timeout=30).stdout
    return out.strip().split("|", 8)


def test_cgroups_below_the_container_root_are_not_read(tmp_path):
    # a Sysbox renter owns the cgroups below its container's: a low limit it wrote there is not the host's
    pod = "system.slice/docker-" + "ab" * 32 + ".scope"
    inner = f"{pod}/renter/docker/{'cd' * 32}"
    files = {
        "system.slice/memory.max": "max",
        "system.slice/cpu.max": "max 100000",
        f"{pod}/memory.max": str(2 * GIB),
        f"{pod}/cpu.max": "800000 100000",
        f"{pod}/cpuset.cpus.effective": "0-7",
        f"{pod}/cpuset.mems.effective": "0-1",
        f"{inner}/memory.max": "104857600",
        f"{inner}/cpu.max": "10000 100000",
        f"{inner}/cpuset.cpus.effective": "0",
        f"{inner}/cpuset.mems.effective": "0",
    }
    host_levels = ("0-7", ";800000 100000;max 100000", "0-1", f";{2 * GIB};max")
    parts = _init_read(tmp_path / "moved", f"/{inner}", files)
    assert (parts[2], parts[3], parts[5], parts[6]) == host_levels
    # the container's own cgroup is still read when init sits in it
    parts = _init_read(tmp_path / "plain", f"/{pod}", files)
    assert (parts[2], parts[3], parts[5], parts[6]) == host_levels


def test_memory_is_not_read_on_a_cgroup_path_without_a_container_id(tmp_path):
    files = {"x/memory.max": "104857600", "x/cpu.max": "max 100000", "x/cpuset.mems.effective": "0"}
    parts = _init_read(tmp_path, "/x", files)
    assert (parts[3], parts[5], parts[6]) == (";max 100000", "", "")


@pytest.mark.asyncio
async def test_raised_oom_score_is_recorded_never_failed(context_factory):
    result = await _run(_ctx(context_factory, _ssh(_container(), init_oom=1000)))
    assert result.passed is True
    assert result.updates["state"].rented_pod_faults == {"1": []}
    assert _findings(result) == ["oom_priority_raised"]
    assert result.event.what_we_saw["pods"][0]["oom_score_adj_init"] == 1000


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ssh", [_ssh(raise_exc=asyncssh.Error(1, "boom")), _ssh(raise_exc=OSError("down")), _ssh(None)]
)
async def test_inability_to_measure_passes(context_factory, ssh):
    result = await _run(_ctx(context_factory, ssh))
    assert result.passed is True
    assert result.event.reason_code == Msg.RESOURCES_UNKNOWN.reason


@pytest.mark.asyncio
async def test_disabled_skips(context_factory):
    ctx = _ctx(context_factory, _ssh(_container(cpuset="2")))
    with patch(SETTINGS) as s:
        s.RENTED_POD_RESOURCES_CHECK_ENABLED = False
        result = await RentedPodResourcesCheck().run(ctx)
    assert result.passed is True
    assert result.event.reason_code == Msg.SKIPPED.reason


@pytest.mark.asyncio
async def test_a_memory_cut_is_recorded_not_scored_until_its_flag_is_on(context_factory):
    container = _container(memory=60 * GIB, memory_label="220")
    ssh = _ssh(container, mems="0-3", memory_max="max", nodes=FOUR_NODES)
    result = await _run(_ctx(context_factory, ssh), memory_scored=False)
    assert _findings(result) == ["memory_reduced"]
    assert result.passed is True
    assert result.event.reason_code == Msg.MEMORY_REDUCED_RECORDED.reason
    assert "rented_pod_resources_passed" not in result.updates


@pytest.mark.asyncio
async def test_a_cpu_cut_fails_with_the_memory_flag_off(context_factory):
    result = await _run(_ctx(context_factory, _ssh(_container(cpuset="0-3"))), memory_scored=False)
    assert result.passed is False


def test_the_memory_cut_is_not_scored_by_default():
    from core.config import Settings

    assert Settings.model_fields["RENTED_POD_MEMORY_SCORE_ENABLED"].default is False


def test_check_on_by_default():
    from core.config import Settings

    assert Settings.model_fields["RENTED_POD_RESOURCES_CHECK_ENABLED"].default is True


# 100 advertised cores; the owner's floor is 95% (MIN_RENTAL_CPU_SHARE) in both cpuset and quota.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "container, findings",
    [
        (_container(cpuset="0-99", nano=0, label="100"), []),
        (_container(cpuset="0-95", nano=0, label="100"), []),
        (_container(cpuset="0-94", nano=0, label="100"), []),
        (_container(cpuset="0-93", nano=0, label="100"), ["cpuset_pinned"]),
        (_container(nano=100_000_000_000, label="100"), []),
        (_container(nano=96_000_000_000, label="100"), []),
        (_container(nano=95_000_000_000, label="100"), []),
        (_container(nano=94_000_000_000, label="100"), ["cpu_quota_reduced"]),
        (_container(nano=0, quota=9_600_000, period=100_000, label="100"), []),
        (_container(nano=0, quota=9_500_000, period=100_000, label="100"), []),
        (_container(nano=0, quota=9_400_000, period=100_000, label="100"), ["cpu_quota_reduced"]),
        (_container(nano=0, quota=4_700_000, label="100"), ["cpu_quota_reduced"]),  # default period
        (_container(nano=0, quota=-1, period=100_000, label="100"), []),  # unlimited
        (_container(nano=0, quota=0, label="100"), []),  # unlimited
        (
            _container(cpuset="0-93", nano=94_000_000_000, label="100"),
            ["cpuset_pinned", "cpu_quota_reduced"],
        ),
    ],
)
async def test_95_percent_floor(context_factory, container, findings):
    result = await _run(_ctx(context_factory, _ssh(container)))
    assert _findings(result) == findings
    assert result.passed is (not findings)


# A host that writes the pod's cgroup directly leaves HostConfig untouched; the init PID's cgroup shows it.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cgroup_cpuset, cpu_max, findings",
    [
        ("0-63", ";800000 100000;max 100000", []),  # the pod's own --cpus 8, host CPUs all usable
        ("2-7", ";800000 100000", ["cpuset_pinned"]),  # cpuset.cpus written on the pod's cgroup
        (
            "0-63",
            ";800000 100000;400000 100000",
            ["cpu_quota_reduced"],
        ),  # a parent slice capped at 4
        ("", "", []),  # cgroup v1 or unreadable: nothing seen, nothing judged
    ],
)
async def test_cgroup_written_directly_is_seen(context_factory, cgroup_cpuset, cpu_max, findings):
    ssh = _ssh(_container(), cgroup_cpuset=cgroup_cpuset, cpu_max=cpu_max)
    result = await _run(_ctx(context_factory, ssh))
    assert _findings(result) == findings
    assert result.passed is (not findings)


# A rental created with no swap (Memory == MemorySwap) gets memory.swap.max 0 at create. The pod can swap only when
# every level of its cgroup path allows it (the kernel stops swap at the first 0), so every level is read.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "swap_max, container, findings, reason",
    [
        (";0;0;0", _container(), [], Msg.RESOURCES_OK.reason),
        (";0;max", _container(), [], Msg.RESOURCES_OK.reason),  # a parent slice reads max on every host; the pod's 0 holds
        (";4294967296;0", _container(), [], Msg.RESOURCES_OK.reason),  # a parent at 0 stops the pod's raised limit
        (";4294967296;max", _container(), ["swap_allowed"], Msg.SWAP_ALLOWED.reason),  # the pod's own scope raised
        (";max;max", _container(), ["swap_allowed"], Msg.SWAP_ALLOWED.reason),
        (";1;max;max", _container(), ["swap_allowed"], Msg.SWAP_ALLOWED.reason),  # any byte above 0 at every level
        (";0;max", _container(memswap=MEMSWAP_ONE_BYTE), [], Msg.RESOURCES_OK.reason),
        (";max;max", _container(memswap=MEMSWAP_ONE_BYTE), ["swap_allowed"], Msg.SWAP_ALLOWED.reason),
        (";max", _container(memswap=32 * GIB), [], Msg.RESOURCES_OK.reason),  # created with swap: not judged
        (";max", _container(memory=0, memswap=0), [], Msg.RESOURCES_OK.reason),  # no memory limit recorded
        ("", _container(), [], Msg.RESOURCES_OK.reason),  # cgroup v1 or unreadable: nothing seen, nothing judged
    ],
)
async def test_swap_allowed_on_the_cgroup_chain_fails(context_factory, swap_max, container, findings, reason):
    result = await _run(_ctx(context_factory, _ssh(container, swap_max=swap_max)))
    assert _findings(result) == findings
    assert result.event.reason_code == reason
    assert result.passed is (not findings)
    if findings:
        assert result.updates["rented_pod_resources_passed"] is False
        assert result.event.what_we_saw["pods"][0]["swap_max_chain"] == swap_max


@pytest.mark.asyncio
async def test_cpu_finding_keeps_its_own_event_beside_swap(context_factory):
    result = await _run(_ctx(context_factory, _ssh(_container(cpuset="2-7"), swap_max=";max")))
    assert result.passed is False
    assert result.event.reason_code == Msg.RESOURCES_REDUCED.reason
    assert _findings(result) == ["cpuset_pinned", "swap_allowed"]


@pytest.mark.asyncio
async def test_swap_allowed_is_recorded_only_while_the_swap_score_is_off(context_factory):
    result = await _run(_ctx(context_factory, _ssh(_container(), swap_max=";max;max")), swap_scored=False)
    assert result.passed is True
    assert result.event.reason_code == Msg.SWAP_ALLOWED_RECORDED.reason
    assert result.event.severity == Msg.SWAP_ALLOWED_RECORDED.severity
    assert _findings(result) == ["swap_allowed"]
    assert "rented_pod_resources_passed" not in result.updates


@pytest.mark.asyncio
async def test_memory_finding_still_fails_beside_unscored_swap(context_factory):
    container = _container(memory=60 * GIB, memswap=60 * GIB, memory_label="220")
    ssh = _ssh(container, mems="0-3", memory_max="max", nodes=FOUR_NODES, swap_max=";max")
    result = await _run(_ctx(context_factory, ssh), swap_scored=False)
    assert result.passed is False
    assert result.event.reason_code == Msg.RESOURCES_REDUCED.reason
    assert _findings(result) == ["memory_reduced", "swap_allowed"]


def test_the_swap_score_is_off_by_default():
    from core.config import Settings

    assert Settings.model_fields["RENTED_POD_SWAP_SCORE_ENABLED"].default is False


def test_the_swap_limit_is_read_at_every_level_of_the_pods_cgroup():
    assert 'cat "$d/memory.swap.max"' in _INIT_READ_SCRIPT


@pytest.mark.asyncio
async def test_memory_guard_coverage_is_counted_in_the_result(context_factory):
    ssh = _ssh(_container())
    inner_run = ssh.run

    async def run(cmd, *args, **kwargs):
        if "MemoryMin" in cmd:
            return SimpleNamespace(exit_status=0, stdout="memory_min_skipped no_systemd\n", stderr="")
        return await inner_run(cmd, *args, **kwargs)

    result = await _run(_ctx(context_factory, SimpleNamespace(run=run)))

    assert result.event.what_we_saw["memory_guard"] == {"set": 0, "failed": ["memory_min no_systemd"]}


@pytest.mark.asyncio
async def test_dry_run_validator_writes_no_memory_guard_on_the_host(context_factory):
    ctx = _ctx(context_factory, _ssh(_container()))
    with patch(SETTINGS) as s, patch(
        "neurons.validators.src.services.task.checks.rented_pod_resources.apply_host_memory_guard"
    ) as guard:
        s.RENTED_POD_RESOURCES_CHECK_ENABLED = True
        s.DRY_RUN = True
        result = await RentedPodResourcesCheck().run(ctx)

    guard.assert_not_called()
    assert result.event.what_we_saw["memory_guard"] == {"set": 0, "failed": []}


@pytest.mark.asyncio
async def test_dead_proc_fuse_mount_is_reported_never_failed(context_factory):
    err = "cat: /proc/4242/root/proc/sys/kernel/hostname: Transport endpoint is not connected"
    result = await _run(_ctx(context_factory, _ssh(_container(), proc_err=err)))
    assert result.passed is True
    # reported per pod so the platform can tell the renter
    assert result.updates["state"].rented_pod_faults == {"1": [Msg.PROC_FUSE_DISCONNECTED.reason]}
    assert result.event.reason_code == Msg.PROC_FUSE_DISCONNECTED.reason
    assert _findings(result) == ["proc_fuse_disconnected"]


@pytest.mark.asyncio
async def test_dead_proc_under_a_sysbox_fs_older_than_the_pod_is_not_a_host_fault(context_factory):
    # the renter's own FUSE mount stacked on /proc/sys and killed: sysbox-fs never restarted under the pod
    err = "Transport endpoint is not connected"
    result = await _run(_ctx(context_factory, _ssh(_container(), proc_err=err, runtime_fault="0")))
    assert result.event.reason_code == Msg.RESOURCES_OK.reason
    assert result.updates["state"].rented_pod_faults == {"1": []}


@pytest.mark.asyncio
async def test_scored_finding_wins_over_dead_proc_fuse_mount(context_factory):
    err = "Transport endpoint is not connected"
    result = await _run(_ctx(context_factory, _ssh(_container(cpuset="2-7"), proc_err=err)))
    assert result.passed is False
    assert result.event.reason_code == Msg.RESOURCES_REDUCED.reason


def test_a_later_checks_verdict_keeps_the_earlier_checks_codes(context_factory):
    ctx = _ctx(context_factory, ssh=None)
    first = pod_verdict_updates(ctx, {"pod_1": [Msg.PROC_FUSE_DISCONNECTED.reason]})["state"]
    ctx = context_factory(state=first, ssh=None)
    # another check finds the pod clean, and a container not on the rented list is not judged
    second = pod_verdict_updates(ctx, {"pod_1": [], "pod_x": ["CODE"]})["state"]
    assert second.rented_pod_faults == {"1": [Msg.PROC_FUSE_DISCONNECTED.reason]}
    assert pod_verdict_updates(context_factory(state=build_state(), ssh=None), {"pod_1": []}) == {}


def test_the_newest_sysbox_fs_is_timed_against_the_pod():
    # an old sysbox-fs left running beside a restarted one would read as older than the pod and hide the restart
    assert "pgrep -xn sysbox-fs" in _INIT_READ_SCRIPT
    # the script runs in the executor container, which has no sysbox-fs binary: the host's is seen through PID 1
    assert "[ -x /proc/1/root/usr/bin/sysbox-fs ]" in _INIT_READ_SCRIPT
    assert "command -v sysbox-fs" not in _INIT_READ_SCRIPT



def _ssh_without_init_line(container):
    inspect = _ssh(container)

    async def run(cmd, *args, **kwargs):
        if cmd.startswith("/usr/bin/docker inspect"):
            return await inspect.run(cmd)
        return SimpleNamespace(exit_status=0, stdout="", stderr="")

    return SimpleNamespace(run=run)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ssh",
    [
        _ssh(_container(), proc_err="cat: /proc/4242/root/proc/sys/kernel/hostname: Permission denied"),
        _ssh_without_init_line(_container()),
    ],
)
async def test_a_failed_proc_read_sends_no_verdict_so_an_earlier_fault_stands(context_factory, ssh):
    # another error, or no line for the pod's init, says nothing about the pod: it must not be sent as [] (clean),
    # which the platform reads as "the fault is gone"
    result = await _run(_ctx(context_factory, ssh))
    assert result.passed is True
    assert "state" not in result.updates


def test_dead_proc_fuse_text_claims_no_cause_and_asks_no_runtime_restart():
    """the read sees only ENOTCONN, never why: it must not tell a provider sysbox-fs restarted (a provider's
    sysbox-fs was still the 13/14 Nov process after our 17 Nov notice said it restarted), nor to restart sysbox"""
    text = Msg.PROC_FUSE_DISCONNECTED.remediation
    assert "stopped or restarted" not in text
    assert "restart it" not in text
    assert "RENTED_POD_OWNERSHIP_RUNTIME_RESTARTED" in text


GIB_KB = 1024 * 1024


GIB_B = 1024 * GIB_KB


def _host_memory(total_gib, unreclaimable_gib, no_cache_gib=None):
    memory = {"mem_total_kb": total_gib * GIB_KB, "outside_workloads_unreclaimable_kb": unreclaimable_gib * GIB_KB}
    if no_cache_gib is not None:
        memory["outside_workloads_no_cache_kb"] = no_cache_gib * GIB_KB
    return memory


def _limited(limit_gib, **kw):
    return _container(memory=limit_gib * GIB_B, **kw)


@pytest.mark.asyncio
async def test_host_ram_far_above_the_reserve_zeroes_the_score(context_factory):
    # a 60 GiB host held 53 GiB outside Lium's containers; the whole-host pod's limit left it 8 GiB
    result = await _run(_ctx(context_factory, _ssh(_limited(52)), _host_memory(60, 53)))
    assert result.passed is False
    assert result.event.reason_code == Msg.HOST_RAM_TAKEN.reason
    assert result.updates == {
        "rented_pod_resources_passed": False, "rented_pod_host_ram_taken": True, "state": ANY,
    }
    assert result.event.what_we_saw["host_ram"] == {
        "total_kb": 60 * GIB_KB, "outside_pods_kb": 53 * GIB_KB, "pods_limit_kb": 52 * GIB_KB,
        "left_kb": 8 * GIB_KB, "allowed_kb": 16 * GIB_KB, "over_allowed": True,
    }


@pytest.mark.asyncio
async def test_a_partial_rental_leaves_the_unrented_share_to_the_host(context_factory):
    # half the GPUs rented: the pod's 26 GiB limit leaves 34 GiB, so 20 GiB outside still lets the renter reach it
    result = await _run(_ctx(context_factory, _ssh(_limited(26)), _host_memory(60, 20)))
    assert result.passed is True
    assert result.event.reason_code == Msg.RESOURCES_OK.reason
    assert result.event.what_we_saw["host_ram"]["over_allowed"] is False


@pytest.mark.asyncio
async def test_host_ram_is_logged_not_scored_until_its_flag_is_on(context_factory):
    result = await _run(_ctx(context_factory, _ssh(_limited(52)), _host_memory(60, 53)), host_ram_scored=False)
    assert result.passed is True
    assert result.event.reason_code == Msg.RESOURCES_OK.reason
    assert "rented_pod_host_ram_taken" not in result.updates
    assert result.event.what_we_saw["host_ram"]["over_allowed"] is True


@pytest.mark.asyncio
async def test_no_host_ram_verdict_when_the_pods_cannot_be_read(context_factory):
    # their memory limits are part of the judgement: without them there is nothing to compare
    ssh = _ssh(raise_exc=asyncssh.ConnectionLost("gone"))
    result = await _run(_ctx(context_factory, ssh, _host_memory(60, 53)))
    assert result.passed is True
    assert result.event.reason_code != Msg.HOST_RAM_TAKEN.reason


@pytest.mark.asyncio
async def test_a_cpu_cut_keeps_its_own_reason_beside_a_host_ram_finding(context_factory):
    result = await _run(_ctx(context_factory, _ssh(_limited(52, cpuset="2-7")), _host_memory(60, 53)))
    assert result.event.reason_code == Msg.RESOURCES_REDUCED.reason
    assert "rented_pod_host_ram_taken" not in result.updates
    assert result.event.what_we_saw["host_ram"]["over_allowed"] is True


def _pods(*limits_gib):
    return [_inspected(_limited(g)) for g in limits_gib]


def test_only_the_kernel_unreclaimable_figure_is_judged():
    # the scrape's figure counts reclaimable kernel memory and the ZFS ARC: 53 GiB there, 6 GiB unreclaimable
    assert host_ram_outside_pods({"host_memory": _host_memory(60, 6, no_cache_gib=53)}, _pods(52)).over_allowed is False
    no_unreclaimable = {"host_memory": {"mem_total_kb": 60 * GIB_KB, "outside_workloads_no_cache_kb": 53 * GIB_KB}}
    assert host_ram_outside_pods(no_unreclaimable, _pods(52)) is None


@pytest.mark.parametrize(
    ("total", "limit", "outside", "over"),
    [
        (504, 498, 21, False),  # an old pod's limit leaves 6 GiB: the documented reserve of 50 counts
        (62, 53, 11, False),  # 2 GiB above what the limit leaves
        (123, 110, 20, False),  # 7 GiB above it
        (60, 52, 16, False),  # exactly the reserve twice
        (60, 52, 17, True),
        (92, 82, 24, True),
        (441, 396, 116, True),
    ],
)
def test_only_a_host_a_whole_reserve_over_is_flagged(total, limit, outside, over):
    assert host_ram_outside_pods({"host_memory": _host_memory(total, outside)}, _pods(limit)).over_allowed is over


def test_a_gb10_is_not_judged():
    # its GPU uses the host's RAM and the driver does not charge it to the pod: 7 GiB outside, 111 once the pod ran
    memory = _host_memory(122, 111)
    gb10 = {"gpu": {"details": [{"name": "NVIDIA GB10"}]}, "host_memory": memory}
    assert host_ram_outside_pods(gb10, _pods(109)) is None
    other = {"gpu": {"details": [{"name": "NVIDIA GeForce RTX 5090"}]}, "host_memory": memory}
    assert host_ram_outside_pods(other, _pods(109)).over_allowed is True


def test_every_pods_limit_counts():
    assert host_ram_outside_pods({"host_memory": _host_memory(60, 20)}, _pods(26, 26)).over_allowed is True
    assert host_ram_outside_pods({"host_memory": _host_memory(60, 20)}, _pods(26)).over_allowed is False
    assert host_ram_outside_pods({"host_memory": _host_memory(60, 9)}, _pods(26, 0)) is None  # no limit: no verdict
    assert host_ram_outside_pods({"host_memory": _host_memory(60, 9)}, []) is None


@pytest.mark.parametrize(
    "specs",
    [
        {},
        {"host_memory": None},
        {"host_memory": {"mem_total_kb": 60 * GIB_KB}},
        {"host_memory": {"mem_total_kb": "60", "outside_workloads_unreclaimable_kb": 53 * GIB_KB}},
        {"host_memory": {"mem_total_kb": 0, "outside_workloads_unreclaimable_kb": 53 * GIB_KB}},
        {"host_memory": {"mem_total_kb": True, "outside_workloads_unreclaimable_kb": 53 * GIB_KB}},
    ],
)
def test_a_missing_or_malformed_reading_is_no_verdict(specs):
    assert host_ram_outside_pods(specs, _pods(52)) is None
