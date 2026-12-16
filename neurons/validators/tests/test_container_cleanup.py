"""Tests for services.container_cleanup.ContainerCleanup.

DAH-1991: cleanup must pick up `health_check_*` in addition to `pod_*` and
`container_*` so a stale backend probe cannot hold the rental port range.

DAH-2375: prune_dangling_anonymous_volumes must reap orphaned anonymous
volumes left behind by historical `docker rm` without `-v`.
"""
import asyncio
import dataclasses
import json
import logging
import random
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

from protocol.vc_protocol.compute_requests import (
    PodRentalActiveResponse,
    RentedExecutor,
    RentedExecutorsResponse,
    RentedPod,
)
from protocol.vc_protocol.validator_requests import ContainerState
from services.const import EDIT_PARKED_SUFFIX, FILLER_CONTAINER_GRACE_MINUTES, PARKED_SUFFIXES
from services.container_cleanup import (
    RENTED_LIST_EMPTY,
    RENTED_LIST_UNAVAILABLE,
    VOLUME_RM_MAX_PER_PASS,
    ContainerCleanup,
    listed_container_names,
    rented_list_unknown_reason,
)
from services.task.checks.port_count import PortCountCheck
from services.task.checks.rental_verification import RentalVerificationCheck
from services.task.checks.stale_container_cleanup import StaleContainerCleanupCheck
from services.task.pipeline import Pipeline
from tests.helpers import build_services


def _ssh_mock_from_calls(call_handler):
    """Return an AsyncMock ssh_client whose .run(cmd) routes to call_handler(cmd)."""
    ssh = AsyncMock()
    ssh.run = AsyncMock(side_effect=call_handler)
    return ssh


NOW_TS = 1_000_000_000


def _ps_line(name: str, label: str, age_min: float | None = 120, now: int = NOW_TS) -> str:
    """One `docker ps` line as the listing prints it: JSON [name, pod id label, CreatedAt]."""
    created = "" if age_min is None else _created_at(now - int(age_min * 60))
    return json.dumps([name, label, created])


def _created_at(ts: int) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d %H:%M:%S +0000 UTC")


def _ps_out(*lines: str, now: int = NOW_TS) -> str:
    """The listing's stdout: the host's `date +%s`, then one line per container."""
    return "\n".join([str(now), *lines])


def _label_of(name: str) -> str:
    """The LIUM_POD_ID_LABEL a Lium create gives; the backend's health_check_ probe has none."""
    if name.startswith("health_check_"):
        return ""
    if name.startswith("container_"):
        return name
    return name.removeprefix("pod_").removeprefix("filler_").removesuffix("__prev")


def _make_ssh_mock(
    containers: list[str],
    ages_by_name: dict[str, int],
    current_ts: int = 1_000_000_000,
    unlabelled: tuple[str, ...] = (),
):
    """Build an ssh mock that simulates:
      - date +%s && docker ps -a filter -> current_ts, then one [name, pod id label, CreatedAt] per
        container (no label for `unlabelled`, no readable CreatedAt when not in ages_by_name)
      - docker rm -fv / volume rm -> success
    """
    rm_calls: list[str] = []

    async def handler(cmd, *args, **kwargs):
        # docker ps -a ... --filter name=... returns the container list
        if "docker ps -a" in cmd:
            lines = [
                _ps_line(
                    name, "" if name in unlabelled else _label_of(name), ages_by_name.get(name), current_ts
                )
                for name in containers
            ]
            return MagicMock(exit_status=0, stdout=_ps_out(*lines, now=current_ts), stderr="")
        # docker rm -f / docker rm -fv
        if "docker rm -f" in cmd:
            rm_calls.append(cmd)
            return MagicMock(exit_status=0, stdout="", stderr="")
        # docker volume rm
        if "docker volume rm" in cmd:
            rm_calls.append(cmd)
            return MagicMock(exit_status=0, stdout="", stderr="")
        return MagicMock(exit_status=0, stdout="", stderr="")

    return _ssh_mock_from_calls(handler), rm_calls


def _rented_data(executor_uuid: str, pods: list[str]):
    """Build a RentedExecutorsResponse-like mock."""
    pod_mocks = [RentedPod(pod_id=f"pod-{i}", container_name=name) for i, name in enumerate(pods)]
    executor_mock = MagicMock(pods=pod_mocks)
    resp = MagicMock()
    resp.executors = {executor_uuid: executor_mock}
    resp.filler_containers_by_executor = {}
    resp.all_filler_containers_by_executor = {}
    resp.read_at = None
    return resp


EXECUTOR_UUID = "00000000-0000-0000-0000-000000000000"

# A rented pod the backend lists but that is not on the host: removal is only allowed against a
# fetched, non-empty rented list, so tests that exercise a removal carry one.
LISTED_LIVE_POD = "pod_listed_live"


def _listed():
    return _rented_data(EXECUTOR_UUID, [LISTED_LIVE_POD])


async def _rental_closed(_name: str) -> bool:
    """The backend's record shows the rental closed on this node: only that lets an unlisted pod_ go."""
    return True


@pytest.mark.asyncio
async def test_cleanup_removes_stale_running_health_check():
    """A running health_check_* older than threshold gets removed (port-freeing case)."""
    name = "health_check_1777040756"
    ssh, rm_calls = _make_ssh_mock(
        containers=[name],
        ages_by_name={name: 30},  # 30 min — older than default 15 min threshold
    )
    cleanup = ContainerCleanup(stale_threshold_minutes=15)

    removed_count, removed_names, _ = await cleanup.cleanup(
        ssh_client=ssh,
        rented_data=_listed(),
        executor_uuid=EXECUTOR_UUID,
    )

    assert removed_count == 1
    assert removed_names == [name]
    assert any("docker rm -f" in c and name in c for c in rm_calls)


@pytest.mark.asyncio
async def test_cleanup_queues_only_after_removal():
    name = "pod_11655dc5-53ba-4a8d-a341-fe6c9d12bda7"
    ssh, rm_calls = _make_ssh_mock(containers=[name], ages_by_name={name: 30})
    order: list[str] = []

    async def on_removed(container_name: str) -> None:
        container_removals = [c for c in rm_calls if "docker rm -f" in c]
        order.append(f"queued {container_name} with {len(container_removals)} removal(s) so far")

    removed_count, removed_names, _ = await ContainerCleanup().cleanup(
        ssh, _listed(), EXECUTOR_UUID, on_removed=on_removed, lium_workload_ended=_rental_closed
    )

    assert removed_names == [name]
    assert order == [f"queued {name} with 1 removal(s) so far"]
    assert any("docker rm -f" in c and name in c for c in rm_calls)


@pytest.mark.asyncio
async def test_a_volume_rm_error_after_a_successful_rm_still_counts_the_container_as_removed():
    """Regression (review of DAH-3338): the volume removal ran inside the same try as `docker rm`,
    so an SSH error on it returned False for a container that was already gone. The caller then
    named it unremovable and dropped its `reaped` report. Fails on the old shape."""
    name = "pod_11655dc5-53ba-4a8d-a341-fe6c9d12bda7"
    ssh, rm_calls = _make_ssh_mock(containers=[name], ages_by_name={name: 30})
    plain_handler = ssh.run.side_effect

    async def handler(cmd, *args, **kwargs):
        if "docker volume rm" in cmd:
            raise OSError("ssh transport closed")
        return await plain_handler(cmd, *args, **kwargs)

    ssh.run.side_effect = handler

    removed_count, removed_names, unremovable = await ContainerCleanup(stale_threshold_minutes=15).cleanup(
        ssh_client=ssh, rented_data=_listed(), executor_uuid=EXECUTOR_UUID, lium_workload_ended=_rental_closed
    )

    assert (removed_count, removed_names, unremovable) == (1, [name], [])
    assert any("docker rm -f" in c and name in c for c in rm_calls)


@pytest.mark.asyncio
async def test_on_removed_runs_before_a_volume_rm_that_hangs():
    """Review 4521984351: a hang in the volume step after `docker rm` lost on_removed, so the gone
    container's GPU processes still failed GpuUsageCheck."""
    name = "pod_11655dc5-53ba-4a8d-a341-fe6c9d12bda7"
    ssh, _ = _make_ssh_mock(containers=[name], ages_by_name={name: 30})
    plain_handler = ssh.run.side_effect

    async def handler(cmd, *args, **kwargs):
        if "docker volume rm" in cmd:
            await asyncio.sleep(60)
        return await plain_handler(cmd, *args, **kwargs)

    ssh.run.side_effect = handler
    on_removed = AsyncMock()

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.5):
            await ContainerCleanup(stale_threshold_minutes=15).cleanup(
                ssh_client=ssh,
                rented_data=_listed(),
                executor_uuid=EXECUTOR_UUID,
                on_removed=on_removed,
                lium_workload_ended=_rental_closed,
            )

    on_removed.assert_awaited_once_with(name)


@pytest.mark.asyncio
async def test_a_docker_rm_error_still_reports_the_container_as_unremovable():
    """Control for the test above: an SSH error on the `docker rm` itself is a failed removal."""
    name = "pod_11655dc5-53ba-4a8d-a341-fe6c9d12bda7"
    ssh, _ = _make_ssh_mock(containers=[name], ages_by_name={name: 30})
    plain_handler = ssh.run.side_effect

    async def handler(cmd, *args, **kwargs):
        if "docker rm -f" in cmd:
            raise OSError("ssh transport closed")
        return await plain_handler(cmd, *args, **kwargs)

    ssh.run.side_effect = handler

    removed_count, removed_names, unremovable = await ContainerCleanup(stale_threshold_minutes=15).cleanup(
        ssh_client=ssh, rented_data=_listed(), executor_uuid=EXECUTOR_UUID, lium_workload_ended=_rental_closed
    )

    assert (removed_count, removed_names, unremovable) == (0, [], [name])


def _removed_volume_names(rm_calls: list[str]) -> list[str]:
    return [c.split("docker volume rm ")[1].split()[0] for c in rm_calls if "docker volume rm" in c]


@pytest.mark.asyncio
async def test_reaper_removes_a_stale_filler_and_only_its_own_volume():
    """A filler create sweeps only filler-labelled volumes, so the reaper must take the `volume_<run id>` of a
    filler it removes, or the preallocated volume holds the disk."""
    filler = "filler_00000000-0000-4000-8000-0000000000a1"
    customer_pod = "pod_00000000-0000-4000-8000-0000000000c1"
    ssh, rm_calls = _make_ssh_mock(containers=[filler, customer_pod], ages_by_name={filler: 30, customer_pod: 30})

    _, removed_names, _ = await ContainerCleanup(stale_threshold_minutes=15).cleanup(
        ssh_client=ssh, rented_data=_rented_data(EXECUTOR_UUID, [customer_pod]), executor_uuid=EXECUTOR_UUID
    )

    assert removed_names == [filler]
    assert _removed_volume_names(rm_calls) == ["volume_00000000-0000-4000-8000-0000000000a1"]


@pytest.mark.parametrize(
    ("stderr", "warned"),
    [
        ("Error response from daemon: volume is in use", True),
        ("", True),
        ("Error response from daemon: get volume_x: no such volume", False),
    ],
    ids=["named_error", "failure_without_output", "volume_already_gone"],
)
@pytest.mark.asyncio
async def test_a_failed_filler_volume_rm_is_logged_unless_the_volume_is_gone(caplog, stderr: str, warned: bool):
    filler = "filler_00000000-0000-4000-8000-0000000000a1"
    ssh, _ = _make_ssh_mock(containers=[filler], ages_by_name={filler: 30})
    plain_handler = ssh.run.side_effect

    async def handler(cmd, *args, **kwargs):
        if "docker volume rm" in cmd:
            # a command ending in `|| true` hides the failure from the caller, as the shell would
            return MagicMock(exit_status=0 if cmd.rstrip().endswith("|| true") else 1, stdout="", stderr=stderr)
        return await plain_handler(cmd, *args, **kwargs)

    ssh.run.side_effect = handler

    with caplog.at_level(logging.WARNING, logger="services.container_cleanup"):
        await ContainerCleanup(stale_threshold_minutes=15).cleanup(
            ssh_client=ssh, rented_data=_listed(), executor_uuid=EXECUTOR_UUID
        )

    logged = any(f"Removed container {filler} but not its volume" in r.getMessage() for r in caplog.records)
    assert logged is warned


@pytest.mark.asyncio
async def test_cleanup_removes_stale_exited_health_check():
    """An exited health_check_* older than threshold is still cleaned up (cosmetic).

    docker ps -a returns both running and exited containers; the cleanup path
    does not branch on status, so exited containers follow the same path.
    Port release already happened on exit — this is cosmetic cleanup only.
    """
    name = "health_check_1600000000"
    ssh, rm_calls = _make_ssh_mock(
        containers=[name],
        ages_by_name={name: 120},
    )
    cleanup = ContainerCleanup(stale_threshold_minutes=15)

    removed_count, removed_names, _ = await cleanup.cleanup(
        ssh_client=ssh,
        rented_data=_listed(),
        executor_uuid=EXECUTOR_UUID,
    )

    assert removed_count == 1
    assert removed_names == [name]


@pytest.mark.asyncio
async def test_cleanup_preserves_young_health_check():
    """A health_check_* younger than threshold is left alone (normal ~30s probe lifecycle)."""
    name = "health_check_1777040800"
    ssh, rm_calls = _make_ssh_mock(
        containers=[name],
        ages_by_name={name: 1},  # 1 min — well under 15-min threshold
    )
    cleanup = ContainerCleanup(stale_threshold_minutes=15)

    removed_count, removed_names, _ = await cleanup.cleanup(
        ssh_client=ssh,
        rented_data=_listed(),
        executor_uuid=EXECUTOR_UUID,
    )

    assert removed_count == 0
    assert removed_names == []
    assert not any("docker rm -f" in c for c in rm_calls)


@pytest.mark.asyncio
async def test_cleanup_preserves_rented_health_check():
    """A container appearing in rented_data is preserved even if old (filter precondition)."""
    name = "health_check_ACTIVE"
    ssh, rm_calls = _make_ssh_mock(
        containers=[name],
        ages_by_name={name: 60},
    )
    cleanup = ContainerCleanup(stale_threshold_minutes=15)

    removed_count, removed_names, _ = await cleanup.cleanup(
        ssh_client=ssh,
        rented_data=_rented_data(EXECUTOR_UUID, [name]),
        executor_uuid=EXECUTOR_UUID,
    )

    assert removed_count == 0
    assert removed_names == []
    assert not any("docker rm -f" in c for c in rm_calls)


@pytest.mark.asyncio
async def test_cleanup_filter_includes_all_rental_prefixes():
    """_get_all_rental_containers issues a docker ps with pod_*, container_*, health_check_*.

    Regression guard for DAH-1991: the prefix list is unified via
    RENTAL_CONTAINER_PREFIXES in services/const.py. If a new prefix is added
    there, both callsites (this one and wait_for_port_check_containers) inherit.
    """
    seen_cmds: list[str] = []

    async def handler(cmd, *args, **kwargs):
        seen_cmds.append(cmd)
        if "docker ps -a" in cmd:
            return MagicMock(exit_status=0, stdout="", stderr="")
        return MagicMock(exit_status=0, stdout="", stderr="")

    ssh = AsyncMock()
    ssh.run = AsyncMock(side_effect=handler)
    cleanup = ContainerCleanup(stale_threshold_minutes=15)

    await cleanup.cleanup(ssh_client=ssh, rented_data=_listed(), executor_uuid=EXECUTOR_UUID)

    ps_cmd = next((c for c in seen_cmds if "docker ps -a" in c), "")
    assert "pod_*" in ps_cmd
    assert "filler_*" in ps_cmd
    assert "container_*" in ps_cmd
    assert "health_check_*" in ps_cmd


@pytest.mark.asyncio
async def test_cleanup_preserves_active_filler_container():
    name = "filler_active"
    ssh, rm_calls = _make_ssh_mock(
        containers=[name],
        ages_by_name={name: 60},
    )
    cleanup = ContainerCleanup(stale_threshold_minutes=15)
    rented_data = _rented_data(EXECUTOR_UUID, [])
    rented_data.filler_containers_by_executor = {EXECUTOR_UUID: name}

    removed_count, removed_names, _ = await cleanup.cleanup(
        ssh_client=ssh,
        rented_data=rented_data,
        executor_uuid=EXECUTOR_UUID,
    )

    assert removed_count == 0
    assert removed_names == []
    assert not any("docker rm -f" in c for c in rm_calls)


@pytest.mark.asyncio
async def test_cleanup_preserves_young_unknown_filler_container():
    name = "filler_young"
    ssh, rm_calls = _make_ssh_mock(
        containers=[name],
        ages_by_name={name: 5},
    )
    cleanup = ContainerCleanup(stale_threshold_minutes=15)

    removed_count, removed_names, _ = await cleanup.cleanup(
        ssh_client=ssh,
        rented_data=_listed(),
        executor_uuid=EXECUTOR_UUID,
    )

    assert removed_count == 0
    assert removed_names == []
    assert not any("docker rm -f" in c for c in rm_calls)


@pytest.mark.asyncio
async def test_cleanup_removes_stale_unknown_filler_container():
    name = "filler_00000000-0000-4000-8000-0000000000a2"
    ssh, rm_calls = _make_ssh_mock(
        containers=[name],
        ages_by_name={name: 30},
    )
    cleanup = ContainerCleanup(stale_threshold_minutes=15)

    removed_count, removed_names, _ = await cleanup.cleanup(
        ssh_client=ssh,
        rented_data=_listed(),
        executor_uuid=EXECUTOR_UUID,
    )

    assert removed_count == 1
    assert removed_names == [name]
    assert any("docker rm -f" in c and name in c for c in rm_calls)
    assert any("docker rm -fv" in c and name in c for c in rm_calls)


# ---------------------------------------------------------------------------
# DAH-1991: force_remove_health_checks — eager cleanup at the spawn site
# (RentalVerificationCheck), no age threshold.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_force_remove_health_checks_issues_filtered_rm_command():
    """The cleanup must issue a single docker ps | xargs docker rm -f scoped to health_check_."""
    seen_cmds: list[str] = []

    async def handler(cmd, *args, **kwargs):
        seen_cmds.append(cmd)
        # Two container IDs echoed (one per line) on docker rm -f stdout.
        return MagicMock(exit_status=0, stdout="abc123\ndef456\n", stderr="")

    ssh = AsyncMock()
    ssh.run = AsyncMock(side_effect=handler)
    cleanup = ContainerCleanup()

    count = await cleanup.force_remove_health_checks(ssh_client=ssh, executor_uuid=EXECUTOR_UUID)

    assert count == 2
    assert len(seen_cmds) == 1
    cmd = seen_cmds[0]
    assert "docker ps --format" in cmd
    assert "name=^health_check_" in cmd
    assert "grep -xE 'health_check_([0-9a-f]{32}|[0-9]{10})'" in cmd
    assert "docker rm -f" in cmd
    # Must NOT mention pod_ or container_ — this method is health_check_-only.
    assert "pod_" not in cmd
    assert "name=^container_" not in cmd


@pytest.mark.asyncio
async def test_force_remove_health_checks_returns_zero_when_nothing_found():
    """Empty stdout from `docker rm -f` means no containers matched."""
    ssh = AsyncMock()
    ssh.run = AsyncMock(return_value=MagicMock(exit_status=0, stdout="", stderr=""))
    cleanup = ContainerCleanup()

    count = await cleanup.force_remove_health_checks(ssh_client=ssh, executor_uuid=EXECUTOR_UUID)

    assert count == 0


@pytest.mark.asyncio
async def test_force_remove_health_checks_ignores_age_threshold():
    """Even with stale_threshold_minutes=15, fresh probes are still removed.

    The whole point of this method is to bypass the age check, since the caller
    has just produced the probe and wants it gone now.
    """
    ssh = AsyncMock()
    ssh.run = AsyncMock(return_value=MagicMock(exit_status=0, stdout="abc123\n", stderr=""))
    cleanup = ContainerCleanup(stale_threshold_minutes=15)

    count = await cleanup.force_remove_health_checks(ssh_client=ssh, executor_uuid=EXECUTOR_UUID)

    # No `docker inspect ... Created` calls were issued — age was never consulted.
    issued = [call.args[0] for call in ssh.run.await_args_list]
    assert not any("docker inspect" in cmd for cmd in issued)
    assert count == 1


@pytest.mark.asyncio
async def test_force_remove_health_checks_swallows_exceptions():
    """SSH failure during cleanup must not propagate — it's best-effort."""
    ssh = AsyncMock()
    ssh.run = AsyncMock(side_effect=Exception("ssh broken"))
    cleanup = ContainerCleanup()

    count = await cleanup.force_remove_health_checks(ssh_client=ssh, executor_uuid=EXECUTOR_UUID)

    assert count == 0


# ---------------------------------------------------------------------------
# DAH-2375: prune_dangling_anonymous_volumes — reap anonymous volumes orphaned
# by container removals without -v.
# ---------------------------------------------------------------------------

ANON_VOLUME_A = "a" * 64
ANON_VOLUME_B = "b" * 64


def _volume_ssh_mock(dangling: list[str]):
    """Build an ssh mock simulating docker volume ls / rm."""
    rm_calls: list[str] = []

    async def handler(cmd, *args, **kwargs):
        if "docker volume ls" in cmd:
            return MagicMock(exit_status=0, stdout="\n".join(dangling), stderr="")
        if "docker volume rm" in cmd:
            rm_calls.append(cmd)
            return MagicMock(exit_status=0, stdout="", stderr="")
        return MagicMock(exit_status=0, stdout="", stderr="")

    return _ssh_mock_from_calls(handler), rm_calls


@pytest.mark.asyncio
async def test_prune_keeps_named_volumes_even_if_dangling():
    ssh, rm_calls = _volume_ssh_mock(
        dangling=["volume_abc", "hc_x", "executor_db_data", "pod_123"],
    )
    cleanup = ContainerCleanup()

    removed = await cleanup.prune_dangling_anonymous_volumes(ssh, EXECUTOR_UUID)

    assert removed == 0
    assert not rm_calls


@pytest.mark.asyncio
async def test_prune_removes_anonymous_keeps_named_mixed():
    ssh, rm_calls = _volume_ssh_mock(
        dangling=[ANON_VOLUME_A, ANON_VOLUME_B, "volume_pod1"],
    )
    cleanup = ContainerCleanup()

    removed = await cleanup.prune_dangling_anonymous_volumes(ssh, EXECUTOR_UUID)

    assert removed == 2
    assert len(rm_calls) == 1
    assert ANON_VOLUME_A in rm_calls[0]
    assert ANON_VOLUME_B in rm_calls[0]
    assert "volume_pod1" not in rm_calls[0]


@pytest.mark.asyncio
async def test_prune_caps_removals_per_pass():
    """A backlog larger than the cap only removes the first VOLUME_RM_MAX_PER_PASS."""
    backlog = [f"{i:064x}" for i in range(VOLUME_RM_MAX_PER_PASS + 50)]
    ssh, rm_calls = _volume_ssh_mock(dangling=backlog)
    cleanup = ContainerCleanup()

    removed = await cleanup.prune_dangling_anonymous_volumes(ssh, EXECUTOR_UUID)

    assert removed == VOLUME_RM_MAX_PER_PASS
    assert len(rm_calls) == 1


@pytest.mark.asyncio
async def test_prune_never_raises_on_ssh_failure():
    ssh = AsyncMock()
    ssh.run = AsyncMock(side_effect=Exception("ssh broken"))
    cleanup = ContainerCleanup()

    removed = await cleanup.prune_dangling_anonymous_volumes(ssh, EXECUTOR_UUID)

    assert removed == 0


@pytest.mark.asyncio
async def test_prune_dry_run_skips_removal():
    ssh, rm_calls = _volume_ssh_mock(dangling=[ANON_VOLUME_A])
    cleanup = ContainerCleanup(dry_run=True)

    removed = await cleanup.prune_dangling_anonymous_volumes(ssh, EXECUTOR_UUID)

    assert removed == 0
    assert not rm_calls


@pytest.mark.asyncio
async def test_cleanup_invokes_volume_prune():
    """cleanup() must trigger the dangling-volume sweep at the end."""
    ssh, rm_calls = _volume_ssh_mock(dangling=[ANON_VOLUME_A])
    cleanup = ContainerCleanup(stale_threshold_minutes=15)

    removed_count, removed_names, _ = await cleanup.cleanup(
        ssh_client=ssh,
        rented_data=_listed(),
        executor_uuid=EXECUTOR_UUID,
    )

    # Container return contract unchanged; the volume was still pruned.
    assert removed_count == 0
    assert removed_names == []
    assert any("docker volume rm" in c and ANON_VOLUME_A in c for c in rm_calls)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rented_data",
    [pytest.param(None, id="fetch-failed-none"), pytest.param(RentedExecutorsResponse(executors={}), id="empty")],
)
async def test_an_empty_or_unknown_rented_list_still_prunes_dangling_volumes(rented_data):
    ssh, rm_calls = _volume_ssh_mock(dangling=[ANON_VOLUME_A])

    result = await ContainerCleanup(stale_threshold_minutes=15).cleanup(
        ssh_client=ssh, rented_data=rented_data, executor_uuid=EXECUTOR_UUID
    )

    assert result == (0, [], [])
    assert any("docker volume rm" in c and ANON_VOLUME_A in c for c in rm_calls)


@pytest.mark.asyncio
async def test_cleanup_preserves_every_filler_bundle_on_split_node():
    # DAH-2465: both bundle fillers must survive the stale-reaper — protecting only one let the
    # validator kill the sibling mid-cycle.
    bundle_a, bundle_b = "filler_bundle_a", "filler_bundle_b"
    ssh, rm_calls = _make_ssh_mock(
        containers=[bundle_a, bundle_b],
        ages_by_name={bundle_a: 60, bundle_b: 60},
    )
    cleanup = ContainerCleanup(stale_threshold_minutes=15)
    rented_data = _rented_data(EXECUTOR_UUID, [])
    rented_data.all_filler_containers_by_executor = {EXECUTOR_UUID: [bundle_a, bundle_b]}

    removed_count, removed_names, _ = await cleanup.cleanup(
        ssh_client=ssh, rented_data=rented_data, executor_uuid=EXECUTOR_UUID
    )

    assert removed_count == 0
    assert removed_names == []
    assert not any("docker rm -f" in c for c in rm_calls)


# ---------------------------------------------------------------------------
# DAH-2991: an orphan dockerd cannot kill (ticket-0287)
# ---------------------------------------------------------------------------

COULD_NOT_KILL = (
    'Error response from daemon: cannot remove container "/pod_x": could not kill: '
    "tried to kill container, but did not receive an exit event"
)


def _make_unkillable_ssh_mock(
    name: str, rm_failures: int, current_ts: int = 1_000_000_000, killed: str = "killed pid=4242 shim=4141"
):
    """docker rm -fv fails `rm_failures` times with dockerd's could-not-kill error, then succeeds."""
    calls: list[str] = []
    state = {"rm_left": rm_failures}

    async def handler(cmd, *args, **kwargs):
        calls.append(cmd)
        if "docker ps -a" in cmd:
            return MagicMock(exit_status=0, stdout=_ps_out(_ps_line(name, _label_of(name), 120, current_ts), now=current_ts), stderr="")
        if "docker rm -f" in cmd:
            if state["rm_left"] > 0:
                state["rm_left"] -= 1
                return MagicMock(exit_status=1, stdout="", stderr=COULD_NOT_KILL)
            return MagicMock(exit_status=0, stdout="", stderr="")
        if ".State.Pid" in cmd:
            return MagicMock(exit_status=0, stdout=killed, stderr="")
        return MagicMock(exit_status=0, stdout="", stderr="")

    return _ssh_mock_from_calls(handler), calls


@pytest.mark.asyncio
async def test_cleanup_kills_processes_directly_when_docker_rm_cannot_kill():
    """rm -f fails with 'did not receive an exit event' -> kill init+shim over ssh -> rm -f again succeeds."""
    name = "pod_11655dc5-53ba-4a8d-a341-fe6c9d12bda7"
    ssh, calls = _make_unkillable_ssh_mock(name, rm_failures=1)

    removed_count, removed_names, unremovable = await ContainerCleanup(stale_threshold_minutes=15).cleanup(
        ssh_client=ssh, rented_data=_listed(), executor_uuid=EXECUTOR_UUID, lium_workload_ended=_rental_closed
    )

    assert removed_names == [name] and unremovable == []
    rm_idx = [i for i, c in enumerate(calls) if "docker rm -f" in c and name in c]
    kill_idx = [i for i, c in enumerate(calls) if ".State.Pid" in c and 'echo "killed pid=' in c and name in c]
    assert len(rm_idx) == 2 and len(kill_idx) == 1
    assert rm_idx[0] < kill_idx[0] < rm_idx[1]


@pytest.mark.asyncio
async def test_cleanup_reports_container_that_survives_the_direct_kill():
    """Still not removable after the escalation -> reported as unremovable, not silently dropped."""
    name = "pod_11655dc5-53ba-4a8d-a341-fe6c9d12bda7"
    ssh, calls = _make_unkillable_ssh_mock(name, rm_failures=2)

    removed_count, removed_names, unremovable = await ContainerCleanup(stale_threshold_minutes=15).cleanup(
        ssh_client=ssh, rented_data=_listed(), executor_uuid=EXECUTOR_UUID, lium_workload_ended=_rental_closed
    )

    assert removed_count == 0 and removed_names == []
    assert unremovable == [name]
    assert sum(1 for c in calls if "docker rm -f" in c and name in c) == 2  # one retry, no loop


@pytest.mark.asyncio
async def test_cleanup_never_removes_a_container_whose_processes_outlived_the_direct_kill():
    """A kill that left processes running (others=failed) keeps the container: an rm that went through would hide
    processes still running on the host behind a removed container."""
    name = "pod_11655dc5-53ba-4a8d-a341-fe6c9d12bda7"
    ssh, calls = _make_unkillable_ssh_mock(
        name, rm_failures=1, killed="killed pid=4242 started=1 shim=4141 others=failed init=gone"
    )

    removed_count, removed_names, unremovable = await ContainerCleanup(stale_threshold_minutes=15).cleanup(
        ssh_client=ssh, rented_data=_listed(), executor_uuid=EXECUTOR_UUID, lium_workload_ended=_rental_closed
    )

    assert removed_count == 0 and removed_names == [] and unremovable == [name]
    assert sum(1 for c in calls if "docker rm -f" in c and name in c) == 1   # no rm after the failed kill


# ---------------------------------------------------------------------------
# Only an empty or missing fleet snapshot means "don't know"; any listed name is protected on every host
# ---------------------------------------------------------------------------

LIVE_POD = "pod_00000000-0000-4000-8000-000000000001"
LIVE_FILLER = "filler_00000000-0000-4000-8000-0000000000f1"
STRAY_POD = "pod_00000000-0000-4000-8000-000000000002"
ELSEWHERE_POD = "pod_00000000-0000-4000-8000-000000000003"


def _real_rented_data(executor_uuid: str, pods: list[str], fillers: list[str] | None = None, key: str | None = None):
    return RentedExecutorsResponse(
        executors={
            (key or executor_uuid): RentedExecutor(
                miner_hotkey="miner-hotkey",
                executor_ip_address="127.0.0.1",
                executor_ip_port="8080",
                pods=[RentedPod(pod_id=name.removeprefix("pod_"), container_name=name) for name in pods],
            )
        },
        all_filler_containers_by_executor={executor_uuid: fillers} if fillers else {},
    )


def _host_with_live_and_stray():
    return _make_ssh_mock(
        containers=[LIVE_POD, LIVE_FILLER, STRAY_POD],
        ages_by_name={LIVE_POD: 28, LIVE_FILLER: 29, STRAY_POD: 60},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rented_data, reason",
    [
        pytest.param(None, RENTED_LIST_UNAVAILABLE, id="fetch-failed-none"),
        pytest.param(RentedExecutorsResponse(executors={}), RENTED_LIST_EMPTY, id="fleet-snapshot-empty"),
        pytest.param(_real_rented_data(EXECUTOR_UUID, []), RENTED_LIST_EMPTY, id="only-executor-listed-with-no-pods"),
    ],
)
async def test_an_empty_or_unknown_fleet_snapshot_removes_nothing_and_warns(rented_data, reason, caplog):
    ssh, rm_calls = _host_with_live_and_stray()

    with caplog.at_level(logging.WARNING, logger="services.container_cleanup"):
        result = await ContainerCleanup(stale_threshold_minutes=15).cleanup(
            ssh_client=ssh, rented_data=rented_data, executor_uuid=EXECUTOR_UUID
        )

    assert result == (0, [], [])
    assert not any("docker rm -f" in c for c in rm_calls)
    assert not any("docker ps -a" in c for c in (call.args[0] for call in ssh.run.call_args_list))
    assert rented_list_unknown_reason(rented_data) == reason
    assert any("snapshot is empty or unknown" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rented_data, expected_removed",
    [
        pytest.param(_real_rented_data(EXECUTOR_UUID, [LIVE_POD], fillers=[LIVE_FILLER]), {STRAY_POD}, id="own-pod-and-filler"),
        pytest.param(_real_rented_data(EXECUTOR_UUID, [], fillers=[LIVE_FILLER]), {LIVE_POD, STRAY_POD}, id="own-filler-only"),
        pytest.param(
            _real_rented_data(EXECUTOR_UUID, [LIVE_POD], fillers=[LIVE_FILLER], key="twin-executor-id"),
            {STRAY_POD},
            id="pod-listed-under-twin-id-filler-under-this-id",
        ),
        pytest.param(
            _real_rented_data("another-node", [ELSEWHERE_POD]),
            {LIVE_POD, LIVE_FILLER, STRAY_POD},
            id="idle-node-orphans-still-reaped",
        ),
        pytest.param(
            # DAH-5510: a moved pod's old container no listed pod names, kept only by the retained list
            _real_rented_data("another-node", [ELSEWHERE_POD]).model_copy(
                update={"retained_container_names": [STRAY_POD]}
            ),
            {LIVE_POD, LIVE_FILLER},
            id="retained-old-container-kept",
        ),
    ],
)
async def test_a_non_empty_snapshot_removes_every_unlisted_container_and_no_listed_one(rented_data, expected_removed):
    ssh, rm_calls = _host_with_live_and_stray()

    removed_count, removed_names, unremovable = await ContainerCleanup(stale_threshold_minutes=15).cleanup(
        ssh_client=ssh, rented_data=rented_data, executor_uuid=EXECUTOR_UUID, lium_workload_ended=_rental_closed
    )

    assert rented_list_unknown_reason(rented_data) is None
    assert (removed_count, set(removed_names), unremovable) == (len(expected_removed), expected_removed, [])


@pytest.mark.asyncio
async def test_cleanup_logs_the_rented_count_not_the_fleet_set(caplog):
    fleet_pods = [f"pod_00000000-0000-4000-8000-{i:012d}" for i in range(500)]
    stale = [f"pod_00000000-0000-4000-9000-{i:012d}" for i in range(5)]
    ssh, _ = _make_ssh_mock(containers=stale, ages_by_name={name: 60 for name in stale})
    rented_data = _real_rented_data("another-node", fleet_pods)

    with caplog.at_level(logging.INFO, logger="services.container_cleanup"):
        removed_count, _, _ = await ContainerCleanup(stale_threshold_minutes=15).cleanup(
            ssh_client=ssh, rented_data=rented_data, executor_uuid=EXECUTOR_UUID, lium_workload_ended=_rental_closed
        )

    cleanup_logs = [r.msg for r in caplog.records if hasattr(r.msg, "to_full_string")]
    assert removed_count == len(stale) and len(cleanup_logs) == len(stale) + 1
    for msg in cleanup_logs:
        assert msg.extra["rented_container_count"] == len(listed_container_names(rented_data))
        assert "4000-8000" not in msg.to_full_string()


@pytest.mark.parametrize("rented_data", [None, _listed(), _rented_data("twin-executor-id", ["pod_on_twin"])])
def test_get_rented_containers_answers_the_dind_volume_sweep_like_listed_container_names(rented_data):
    # #1448's prune_orphaned_dind_volumes calls it with this signature
    names = ContainerCleanup()._get_rented_containers(rented_data, EXECUTOR_UUID)

    assert names == listed_container_names(rented_data)


@pytest.mark.parametrize("validator_dry_run", [False, True])
def test_pipeline_factory_cleanup_dry_run_follows_validator_dry_run(monkeypatch, validator_dry_run):
    """DAH-4330: no separate cleanup toggle; cleanup only reports under the validator's DRY_RUN."""
    from core.config import settings
    from services.task import pipeline_factory as pipeline_factory_module

    monkeypatch.setattr(pipeline_factory_module, "InspectorValidationService", MagicMock)
    monkeypatch.setattr(settings, "DRY_RUN", validator_dry_run)
    factory = pipeline_factory_module.PipelineFactory(*(MagicMock() for _ in range(7)))

    assert factory.container_cleanup.dry_run is validator_dry_run
    assert not hasattr(settings, "CONTAINER_CLEANUP_DRY_RUN")


def test_listed_container_names_protects_the_pod_container_of_an_unnamed_pod():
    # DAH-4315: the backend lists a new pod before it records the container name
    names = listed_container_names(_rented_data(EXECUTOR_UUID, [""]))

    assert "pod_pod-0" in names and "pod_pod-0__prev" in names
    assert "" not in names and "__prev" not in names


def test_listed_container_names_keeps_a_moved_pods_retained_old_container():
    # DAH-5510: the backend keeps a moved pod's old container on the node it left until its removal time
    data = RentedExecutorsResponse(executors={}, retained_container_names=["pod_moved"])

    assert "pod_moved" in listed_container_names(data)
    assert rented_list_unknown_reason(data) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", ["__prev", "__stopped"])
async def test_a_retained_pods_parked_container_survives_the_periodic_cleanup(suffix):
    parked = f"{STRAY_POD}{suffix}"
    ssh, rm_calls = _make_ssh_mock(containers=[LIVE_POD, parked], ages_by_name={LIVE_POD: 60, parked: 60})
    rented_data = _real_rented_data("another-node", [ELSEWHERE_POD]).model_copy(
        update={"retained_container_names": [STRAY_POD]}
    )

    _, removed_names, _ = await ContainerCleanup(stale_threshold_minutes=15).cleanup(
        ssh_client=ssh, rented_data=rented_data, executor_uuid=EXECUTOR_UUID, lium_workload_ended=_rental_closed
    )

    assert removed_names == [LIVE_POD]


def test_listed_container_names_reads_a_snapshot_shape_without_the_retained_list():
    from types import SimpleNamespace

    data = SimpleNamespace(executors={}, all_filler_containers_by_executor={"e": ["filler_x"]}, filler_containers_by_executor={})

    assert listed_container_names(data) == {"filler_x"}


PROVIDER_NAMES = [
    "podman",
    "mypod_x",
    "pod_customer",
    "filler_1",
    "container_dindtest",
    "health_check_customer",
    "health_check_",
    "my_pod_00000000-0000-4000-8000-000000000001",
]
# a name Lium gives, on a container without the label, and no backend record to confirm it by
LEGACY_UNPROVABLE_NAMES = ["container_5F7X5UpKSr26KU3jKfpLmT8kuKtBNyHhEnfS8xtxPCqCb13p_40016"]
LEGACY_POD = "pod_00000000-0000-4000-8000-0000000000e1"
LEGACY_FILLER = "filler_00000000-0000-4000-8000-0000000000e2"


@pytest.mark.asyncio
async def test_an_unlabelled_container_is_never_removed_whatever_its_name():
    """DAH-5117: prod removed a provider's "podman" (25 Oct); only Lium's label authorises it."""
    legacy = [LEGACY_POD, f"{LEGACY_POD}__prev", LEGACY_FILLER]
    names = PROVIDER_NAMES + LEGACY_UNPROVABLE_NAMES + legacy
    ssh, rm_calls = _make_ssh_mock(names, {name: 60 for name in names}, unlabelled=tuple(names))
    ended = AsyncMock(return_value=False)

    result = await ContainerCleanup().cleanup(
        ssh, _listed(), EXECUTOR_UUID, lium_workload_ended=ended
    )

    assert result == (0, [], [])
    assert not any("docker rm -f" in c for c in rm_calls)
    # only Lium's exact pod/filler names are worth asking the backend about
    assert sorted(call.args[0] for call in ended.await_args_list) == sorted(legacy)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name, removed",
    [
        ("health_check_0123456789abcdef0123456789abcdef", True),  # health_check_{uuid4().hex}
        ("health_check_1777040800", True),  # the backend's older int(time.time()) suffix
        ("health_check_customer", False),
        ("health_check_", False),
        ("health_check_0123456789ABCDEF0123456789ABCDEF", False),
        ("health_check_17770408001", False),
    ],
)
async def test_an_unlabelled_health_check_is_removed_only_under_the_backends_exact_name(
    name, removed
):
    ssh, commands = _make_ssh_mock([name], {name: 30})

    result = await ContainerCleanup().cleanup(ssh, _listed(), EXECUTOR_UUID)

    assert result == ((1, [name], []) if removed else (0, [], []))
    assert any("docker rm -f" in c for c in commands) is removed


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [LEGACY_POD, f"{LEGACY_POD}__prev", LEGACY_FILLER])
@pytest.mark.parametrize("ended", [None, False, True])
async def test_a_legacy_container_is_removed_only_when_the_backends_record_shows_it_ended(
    name, ended
):
    ssh, rm_calls = _make_ssh_mock([name], {name: 60}, unlabelled=(name,))
    callback = None if ended is None else AsyncMock(return_value=ended)

    result = await ContainerCleanup().cleanup(
        ssh, _listed(), EXECUTOR_UUID, lium_workload_ended=callback
    )

    assert result == ((1, [name], []) if ended else (0, [], []))
    if callback is not None:
        callback.assert_awaited_once_with(name)


@pytest.mark.asyncio
async def test_a_labelled_container_whose_pod_is_live_stays_under_any_name():
    """The label names the pod: a live pod's container stays under a name the snapshot does not list."""
    renamed = "pod_00000000-0000-4000-8000-0000000000d1"
    ssh, rm_calls = _make_ssh_mock([renamed], {renamed: 60})
    rented_data = _real_rented_data(EXECUTOR_UUID, [])
    rented_data.executors[EXECUTOR_UUID].pods = [
        RentedPod(pod_id=renamed.removeprefix("pod_"), container_name="pod_named_otherwise")
    ]

    result = await ContainerCleanup().cleanup(ssh, rented_data, EXECUTOR_UUID)

    assert result == (0, [], [])
    assert not any("docker rm -f" in c for c in rm_calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [STRAY_POD, f"{STRAY_POD}__prev", LEGACY_FILLER])
async def test_an_inherited_label_naming_another_live_pod_does_not_keep_an_ended_container(name):
    """A renter's image can carry io.lium.pod_id=<another live pod>; only a label bound to the name counts."""
    ssh, rm_calls = _make_ssh_mock([name], {name: 60})
    handler = ssh.run.side_effect

    async def inherited_label(cmd, *args, **kwargs):
        if "docker ps -a" in cmd:
            return MagicMock(exit_status=0, stdout=_ps_out(_ps_line(name, LIVE_POD.removeprefix("pod_"), 60)), stderr="")
        return await handler(cmd, *args, **kwargs)

    ssh.run.side_effect = inherited_label
    ended = AsyncMock(return_value=True)

    result = await ContainerCleanup().cleanup(
        ssh, _real_rented_data(EXECUTOR_UUID, [LIVE_POD]), EXECUTOR_UUID, lium_workload_ended=ended
    )

    assert result == (1, [name], [])
    ended.assert_awaited_once_with(name)  # treated as unlabelled: the legacy rule decides


@pytest.mark.parametrize(
    "name, label, bound",
    [
        ("pod_a", "a", True),
        ("pod_a__prev", "a", True),
        ("filler_r", "r", True),
        ("pod_a", "b", False),
        ("pod_a", "pod_a", False),
        ("container_x_1", "container_x_1", True),
        ("container_x_1", "x_1", False),
        ("health_check_1777040800", "other", False),
        ("pod_a", "", False),
    ],
)
def test_a_pod_id_label_counts_only_when_bound_to_the_name(name, label, bound):
    from services.container_cleanup import _bound_pod_id_label

    assert _bound_pod_id_label(name, label) == (label if bound else "")


@pytest.mark.asyncio
async def test_the_listing_reads_each_containers_pod_id_label():
    seen: list[str] = []

    async def handler(cmd, *args, **kwargs):
        seen.append(cmd)
        stdout = _ps_out(_ps_line("pod_a", "a"), _ps_line("podman", "")) + "\n"
        return MagicMock(exit_status=0, stdout=stdout, stderr="")

    ssh = AsyncMock()
    ssh.run = AsyncMock(side_effect=handler)

    listed = await ContainerCleanup()._get_all_rental_containers(ssh)

    assert listed == [("pod_a", "a", 120), ("podman", "", 120)]
    assert len(seen) == 1  # DAH-7109: ages come with the listing, no per-container inspect or date
    assert seen[0].startswith("date +%s && ")
    assert """--format '[{{json .Names}},{{json (.Label "io.lium.pod_id")}},{{json .CreatedAt}}]'""" in seen[0]


@pytest.mark.asyncio
async def test_a_multiline_pod_id_label_cannot_forge_a_second_container_record():
    forged = "ignored\nprovider_db|provider_db\n[\"provider_db\",\"provider_db\"]"

    async def handler(cmd, *args, **kwargs):
        return MagicMock(exit_status=0, stdout=_ps_out(_ps_line("pod_a", forged)) + "\n", stderr="")

    ssh = AsyncMock()
    ssh.run = AsyncMock(side_effect=handler)

    listed = await ContainerCleanup()._get_all_rental_containers(ssh)

    assert listed == [("pod_a", forged, 120)]  # one container, one record; the label stays inside it


@pytest.mark.asyncio
async def test_an_unparseable_listing_line_is_skipped():
    async def handler(cmd, *args, **kwargs):
        stdout = _ps_out('provider_db|provider_db', '["x"]', _ps_line("pod_a", "a"))
        return MagicMock(exit_status=0, stdout=stdout, stderr="")

    ssh = AsyncMock()
    ssh.run = AsyncMock(side_effect=handler)

    assert await ContainerCleanup()._get_all_rental_containers(ssh) == [("pod_a", "a", 120)]


@pytest.mark.asyncio
async def test_a_listing_without_the_host_clock_gives_no_age_so_nothing_is_old_enough_to_remove():
    async def handler(cmd, *args, **kwargs):
        return MagicMock(exit_status=0, stdout="not-a-time\n" + _ps_line("pod_a", "a"), stderr="")

    ssh = AsyncMock()
    ssh.run = AsyncMock(side_effect=handler)

    assert await ContainerCleanup()._get_all_rental_containers(ssh) == [("pod_a", "a", None)]


def _cleanup_check_ctx(removed: list[str], gpu_processes: list[dict], backend=None, redis=None):
    from tests.helpers import build_services, build_state, make_context

    cleanup = AsyncMock()

    async def remove(**kwargs):  # as the real cleanup: a labelled removal asks for its lookup slot first
        gone = [name for name in removed if kwargs["reserve_removal"](name)]
        return len(gone), gone, []

    cleanup.cleanup.side_effect = remove
    cleanup.sweep_abandoned_download_temporaries.return_value = 0
    cleanup.reclaim_dphn_cache_when_disk_is_tight.return_value = 0
    cleanup.remove_engy_caches.return_value = 0
    if redis is None:
        redis = AsyncMock()
        redis.sadd.return_value = 0  # seen before: no first-sight grace
        redis.hgetall.return_value = {}
    overrides = {"backend": backend} if backend else {}
    return make_context(
        services=build_services(container_cleanup=cleanup, redis=redis, **overrides),
        state=build_state(
            rented_data=_real_rented_data("another-node", [LIVE_POD]), gpu_processes=gpu_processes
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "removed, owner, dropped",
    [
        ("filler_00000000-0000-4000-8000-0000000000a1", "THIS", True),
        ("pod_00000000-0000-4000-8000-0000000000a1", "THIS", True),
        # review 5644590326: removed by label alone, no backend record of it ending here
        ("filler_00000000-0000-4000-8000-0000000000a1", None, False),
        ("pod_00000000-0000-4000-8000-0000000000a1", "another-node", False),
        ("health_check_1777040800", None, False),
    ],
)
async def test_the_check_drops_the_gpu_processes_only_of_backend_confirmed_removals(
    removed, owner, dropped
):
    """The processes were read before the cleanup; a reaped container's count in no later check,
    but only when the backend confirms it was Lium's: a forged label recreated each cycle must not
    exempt its GPU load from the gate every cycle."""
    from protocol.vc_protocol.compute_requests import (
        FillerRunActiveResponse,
        PodRentalActiveResponse,
    )
    from services.task.checks.stale_container_cleanup import StaleContainerCleanupCheck

    backend = AsyncMock()
    reaped = {"pid": 1, "container_name": removed}
    foreign = {"pid": 2, "container_name": "my_miner"}
    ctx = _cleanup_check_ctx([removed], [reaped, foreign], backend=backend)
    executor_id = str(ctx.executor.uuid) if owner == "THIS" else owner
    backend.get_filler_run_active.return_value = FillerRunActiveResponse(
        active=False, status="STOPPED", executor_id=executor_id
    )
    backend.get_pod_rental_active.return_value = PodRentalActiveResponse(
        active=False, rental_closed_at=CLOSED, executor_id=executor_id
    )

    result = await StaleContainerCleanupCheck().run(ctx)

    assert result.passed is True
    assert result.updates["state"].gpu_processes == ([foreign] if dropped else [reaped, foreign])


def _ended_here_backend(ctx_holder: dict):
    """A backend whose records show every pod and filler ended on the context's node."""
    from protocol.vc_protocol.compute_requests import (
        FillerRunActiveResponse,
        PodRentalActiveResponse,
    )

    backend = AsyncMock()

    async def pod(_id):
        return PodRentalActiveResponse(
            active=False, rental_closed_at=CLOSED, executor_id=str(ctx_holder["ctx"].executor.uuid)
        )

    async def filler(_id):
        return FillerRunActiveResponse(
            active=False, status="STOPPED", executor_id=str(ctx_holder["ctx"].executor.uuid)
        )

    backend.get_pod_rental_active.side_effect = pod
    backend.get_filler_run_active.side_effect = filler
    return backend


class _DictRedis:
    """Just the hash calls the check makes, kept across runs like the real redis."""

    def __init__(self):
        self.hashes: dict[str, dict[str, str]] = {}

    async def sadd(self, key, member):
        return 0  # seen before: no first-sight grace

    async def hgetall(self, key):
        return dict(self.hashes.get(key, {}))

    async def hset(self, key, field, value):
        self.hashes.setdefault(key, {})[field] = value

    async def hdel(self, key, *fields):
        for field in fields:
            self.hashes.get(key, {}).pop(field, None)

    async def expire(self, key, seconds):
        return True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first, second",
    [
        ("pod_00000000-0000-4000-8000-0000000000a1", "pod_00000000-0000-4000-8000-0000000000a1"),
        ("filler_00000000-0000-4000-8000-0000000000a1", "filler_00000000-0000-4000-8000-0000000000a1"),
        # an edit-parked copy is the same record
        ("pod_00000000-0000-4000-8000-0000000000a1", f"pod_00000000-0000-4000-8000-0000000000a1{EDIT_PARKED_SUFFIX}"),
        # review 4392604823: another spelling of the same UUID is the same record
        ("pod_00000000-0000-4000-8000-0000000000a1", "pod_00000000-0000-4000-8000-0000000000A1"),
        ("pod_00000000-0000-4000-8000-0000000000a1", "pod_000000000000400080000000000000a1"),
        ("filler_00000000-0000-4000-8000-0000000000a1", "filler_00000000-0000-4000-8000-0000000000A1"),
        ("filler_00000000-0000-4000-8000-0000000000a1", f"filler_000000000000400080000000000000a1{EDIT_PARKED_SUFFIX}"),
    ],
)
async def test_a_container_recreated_under_an_ended_id_keeps_its_gpu_processes_the_second_time(first, second):
    """Review 4373847343: the ended record replays, so the exemption is one-shot. Cycle 1 removes
    the leftover and drops its processes; the provider recreates it, cycle 2 removes it again and
    its processes count, so the GPU and tenant checks fail the node."""
    from services.task.checks.stale_container_cleanup import StaleContainerCleanupCheck

    redis = _DictRedis()
    check = StaleContainerCleanupCheck()
    results = []
    for name in (first, second):
        holder: dict = {}
        processes = [{"pid": 1, "container_name": name}]
        ctx = holder["ctx"] = _cleanup_check_ctx([name], processes, backend=_ended_here_backend(holder), redis=redis)
        results.append((await check.run(ctx)).updates["state"].gpu_processes)

    assert results == [[], [{"pid": 1, "container_name": second}]]


@pytest.mark.asyncio
async def test_a_consumed_exemption_never_re_arms_with_age(monkeypatch):
    """Review 4374006889: a marker written long ago still blocks a recreated container, and the
    exemption hash is never given a TTL."""
    from services.task.checks.stale_container_cleanup import StaleContainerCleanupCheck

    name = "pod_00000000-0000-4000-8000-0000000000a1"
    redis = _DictRedis()
    expired: list[str] = []

    async def expire(key, seconds):
        expired.append(key)

    monkeypatch.setattr(redis, "expire", expire)
    redis.hashes["reaped_gpu_exempt:executor-123"] = {name: "2020-01-01T00:00:00+00:00"}
    processes = [{"pid": 1, "container_name": name}]
    holder: dict = {}
    ctx = holder["ctx"] = _cleanup_check_ctx([name], processes, backend=_ended_here_backend(holder), redis=redis)

    result = await StaleContainerCleanupCheck().run(ctx)

    assert result.updates["state"].gpu_processes == processes
    assert redis.hashes["reaped_gpu_exempt:executor-123"] == {name: "2020-01-01T00:00:00+00:00"}
    assert not [key for key in expired if key.startswith("reaped_gpu_exempt:")]


@pytest.mark.asyncio
async def test_an_unreadable_exemption_record_keeps_the_removed_containers_gpu_processes():
    from services.task.checks.stale_container_cleanup import StaleContainerCleanupCheck

    name = "pod_00000000-0000-4000-8000-0000000000a1"
    processes = [{"pid": 1, "container_name": name}]
    holder: dict = {}
    ctx = holder["ctx"] = _cleanup_check_ctx([name], processes, backend=_ended_here_backend(holder))
    ctx.services.redis.hgetall.side_effect = RuntimeError("redis down")

    result = await StaleContainerCleanupCheck().run(ctx)

    assert result.updates["state"].gpu_processes == processes


@pytest.mark.asyncio
async def test_a_confirmed_container_that_survives_docker_rm_keeps_its_gpu_processes():
    """Review 4371963872: confirmed STOPPED and owned here, but docker rm failed: still running."""
    from services.task.checks.stale_container_cleanup import StaleContainerCleanupCheck

    name = "filler_00000000-0000-4000-8000-0000000000a1"
    processes = [{"pid": 1, "container_name": name}]
    holder: dict = {}
    ctx = holder["ctx"] = _cleanup_check_ctx([], processes, backend=_ended_here_backend(holder))

    async def cleanup(**kwargs):
        assert await kwargs["lium_workload_ended"](name) is True
        return 0, [], [name]  # the rm failed

    ctx.services.container_cleanup.cleanup.side_effect = cleanup

    result = await StaleContainerCleanupCheck().run(ctx)

    assert result.updates["state"].gpu_processes == processes
    assert result.updates["state"].orphaned_containers == [name]


@pytest.mark.asyncio
async def test_backend_lookups_are_capped_per_node_per_cycle(caplog):
    """Review 4371963877: thousands of unlabelled pod_/filler_ names must not each cost a backend
    request; the excess is left alone (not removed, its GPU load still counts) and the cap is logged."""
    from services.const import LIUM_WORKLOAD_LOOKUPS_PER_CYCLE as CAP
    from services.task.checks.stale_container_cleanup import StaleContainerCleanupCheck

    names = [f"pod_00000000-0000-4000-8000-{i:012x}" for i in range(CAP + 5)]
    processes = [{"pid": i, "container_name": name} for i, name in enumerate(names)]
    holder: dict = {}
    backend = _ended_here_backend(holder)
    ctx = holder["ctx"] = _cleanup_check_ctx([], processes, backend=backend)

    async def cleanup(**kwargs):
        removed = [name for name in names if await kwargs["lium_workload_ended"](name)]
        return len(removed), removed, []

    ctx.services.container_cleanup.cleanup.side_effect = cleanup

    with caplog.at_level(logging.WARNING):
        result = await StaleContainerCleanupCheck().run(ctx)

    assert backend.get_pod_rental_active.await_count == CAP
    assert result.updates["state"].gpu_processes == processes[CAP:]
    assert "Backend lookup cap reached" in caplog.text


@pytest.mark.asyncio
async def test_the_lookup_order_rotates_so_forged_names_cannot_starve_a_real_leftover():
    """With more unlabelled candidates than the lookup cap, each cycle asks about a fresh random
    order, so a real leftover behind 10+ forged names is checked within a few cycles."""
    from services.const import LIUM_WORKLOAD_LOOKUPS_PER_CYCLE as CAP

    forged = [f"pod_00000000-0000-4000-8000-{i:012x}" for i in range(1, CAP + 6)]
    real = "filler_00000000-0000-4000-8000-0000000000ff"
    names = [*forged, real]  # docker lists the real one last
    ssh, _ = _make_ssh_mock(names, {name: 60 for name in names}, unlabelled=tuple(names))

    async def cycle(seed: int) -> list[str]:
        asked: list[str] = []

        async def ended(name: str) -> bool:
            if len(asked) >= CAP:
                return False  # the check's cap: no lookup made
            asked.append(name)
            return False

        random.seed(seed)
        await ContainerCleanup().cleanup(ssh, _listed(), EXECUTOR_UUID, lium_workload_ended=ended)
        return asked

    first, second = await cycle(1), await cycle(2)
    assert len(first) == len(second) == CAP
    assert first != second
    assert any([real in await cycle(seed) for seed in range(20)])


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [9, 10, 11])
async def test_no_container_is_removed_without_a_lookup_slot_for_its_gpu_exemption(count):
    """Review 4372126117: past the lookup cap a GPU-holding pod is deferred, never removed and still
    counted; every removal holding a GPU process drops it; a foreign process always counts."""
    from services.const import LIUM_WORKLOAD_LOOKUPS_PER_CYCLE as CAP
    from services.task.checks.stale_container_cleanup import StaleContainerCleanupCheck
    from tests.helpers import build_services

    names = [
        f"{'filler' if i % 3 == 2 else 'pod'}_00000000-0000-4000-8000-{i + 0xa0:012x}" for i in range(count)
    ]
    legacy = tuple(names[1::2])  # unlabelled: confirmed before removal; the rest carry their label
    ssh, _ = _make_ssh_mock(names, {name: 60 for name in names}, unlabelled=legacy)
    foreign = {"pid": 999, "container_name": "my_miner"}
    processes = [*({"pid": i, "container_name": name} for i, name in enumerate(names)), foreign]
    holder: dict = {}
    backend = _ended_here_backend(holder)
    ctx = holder["ctx"] = _cleanup_check_ctx([], processes, backend=backend)
    ctx = holder["ctx"] = ctx.model_copy(
        update={
            "ssh": ssh,
            "services": build_services(
                container_cleanup=ContainerCleanup(), redis=ctx.services.redis, backend=backend
            ),
        }
    )

    result = await StaleContainerCleanupCheck().run(ctx)

    removed = set(result.event.what_we_saw["removed_containers"])
    left = result.updates["state"].gpu_processes
    assert len(removed) == min(count, CAP)
    assert foreign in left
    assert {p["container_name"] for p in left} == {*(set(names) - removed), "my_miner"}
    lookups = backend.get_pod_rental_active.await_count + backend.get_filler_run_active.await_count
    assert lookups <= CAP


@pytest.mark.asyncio
async def test_a_failed_backend_read_keeps_the_removed_containers_gpu_processes():
    from services.task.checks.stale_container_cleanup import StaleContainerCleanupCheck

    backend = AsyncMock()
    backend.get_pod_rental_active.side_effect = RuntimeError("backend down")
    removed = "pod_00000000-0000-4000-8000-0000000000a1"
    processes = [{"pid": 1, "container_name": removed}]
    ctx = _cleanup_check_ctx([removed], processes, backend=backend)

    result = await StaleContainerCleanupCheck().run(ctx)

    assert result.updates["state"].gpu_processes == processes


CLOSED = "2026-10-25T00:00:00Z"
ENDED = {"active": False, "rental_closed_at": CLOSED}
BALANCE_STOP = {"active": False, "status": "DELETING", "balance_cleanup_allowed": True}


def _pending_cleanup_context(*, present=False, miner="miner-hotkey", sibling=False):
    backend = AsyncMock()
    ctx = _cleanup_check_ctx([], [], backend=backend, redis=_DictRedis())
    backend.get_pod_rental_active.return_value = PodRentalActiveResponse(**ENDED, executor_id=ctx.executor.uuid)
    ssh, commands = _make_ssh_mock([STRAY_POD] if present else [], {STRAY_POD: 90})
    rented = _real_rented_data(ctx.executor.uuid if sibling else "elsewhere", [LIVE_POD])
    pending = {
        "pod_id": STRAY_POD.removeprefix("pod_"),
        "container_name": STRAY_POD,
        "container_id": "b" * 64,
        "rental_id": "00000000-0000-4000-8000-0000000000a1",
        "miner_hotkey": miner,
    }
    rented = RentedExecutorsResponse(
        executors=rented.executors, cleanup_pending_by_executor={ctx.executor.uuid: [pending]}
    )
    return ctx.model_copy(update={
        "ssh": ssh,
        "services": build_services(container_cleanup=ContainerCleanup(), redis=ctx.services.redis, backend=backend),
        "state": dataclasses.replace(ctx.state, rented_data=rented, verified_port_count=2, declared_port_count=14),
    }), commands


@pytest.mark.asyncio
async def test_an_interrupted_removal_does_not_queue_a_reap():
    ctx, _ = _pending_cleanup_context(present=True)
    run = ctx.ssh.run.side_effect

    async def interrupt(command, **kwargs):
        if "docker rm -f" in command and STRAY_POD in command:
            raise asyncio.CancelledError
        return await run(command, **kwargs)

    ctx.ssh.run.side_effect = interrupt
    with pytest.raises(asyncio.CancelledError):
        await StaleContainerCleanupCheck().run(ctx)

    assert not ctx.services.redis.hashes


@pytest.mark.asyncio
@pytest.mark.parametrize("present,sibling", [(True, False), (False, False), (False, True)])
async def test_pending_absence_survives_a_port_failure_or_a_rented_neighbor(present, sibling):
    ctx, commands = _pending_cleanup_context(present=present, sibling=sibling)
    run = ctx.ssh.run.side_effect

    async def inspect(command, **kwargs):
        if command.startswith("/usr/bin/docker inspect"):
            assert not present or any("docker rm -f" in cmd and STRAY_POD in cmd for cmd in commands)
            targets = [STRAY_POD, *(STRAY_POD + suffix for suffix in PARKED_SUFFIXES), "b" * 64]
            assert all(target in command.split() for target in targets)
            return MagicMock(exit_status=1, stdout="", stderr="\n".join(f"Error: No such object: {s}" for s in targets))
        return await run(command, **kwargs)

    ctx.ssh.run.side_effect = inspect
    later = RentalVerificationCheck()
    later.run = AsyncMock()
    pipeline = Pipeline([StaleContainerCleanupCheck(), PortCountCheck(), *([] if sibling else [later])], AsyncMock())
    passed, events, end = await pipeline.run(ctx)

    assert passed == sibling
    if not sibling:
        assert events[-1].reason_code == "INSUFFICIENT_PORTS"
        later.run.assert_not_awaited()
    assert [(s.pod_id, s.container_state, s.cleanup_rental_id) for s in end.state.pod_states] == [
        (STRAY_POD.removeprefix("pod_"), ContainerState.ABSENT, "00000000-0000-4000-8000-0000000000a1")
    ]
    assert not any(LIVE_POD in command for command in commands)


def _pending_cleanup_with_only_a_volume():
    ctx, _ = _pending_cleanup_context()
    run = ctx.ssh.run.side_effect
    inspections = []

    async def inspect(command, **kwargs):
        if not command.startswith("/usr/bin/docker inspect"):
            return await run(command, **kwargs)
        inspections.append(command)
        if "--type container" not in command:
            # Docker finds the volume, which has no .State.Status, and never reports the missing container.
            return MagicMock(exit_status=1, stdout="", stderr='template parsing error: map has no entry for key "State"')
        targets = command.split(" -- ")[1].split()
        stderr = "\n".join(f"Error response from daemon: No such container: {target}" for target in targets)
        return MagicMock(exit_status=1, stdout="", stderr=stderr)

    ctx.ssh.run.side_effect = inspect
    return ctx, inspections


@pytest.mark.asyncio
async def test_only_the_regular_run_can_confirm_cleanup_under_a_shared_batch_id():
    ctx, inspections = _pending_cleanup_with_only_a_volume()
    regular = dataclasses.replace(ctx.config, job_batch_id="2026-12-15 14:00:00", first_pass=False)
    express = dataclasses.replace(regular, first_pass=True)
    check = StaleContainerCleanupCheck()

    cycle = await check.run(ctx.model_copy(update={"config": regular}))
    recheck = await check.run(ctx.model_copy(update={"config": express}))

    assert [s.container_state for s in cycle.updates["state"].pod_states] == [ContainerState.ABSENT]
    assert not recheck.updates.get("state", ctx.state).pod_states
    assert len(inspections) == 1


@pytest.mark.asyncio
async def test_a_volume_with_the_same_name_does_not_hide_a_missing_container():
    ctx, _ = _pending_cleanup_with_only_a_volume()

    checked = await StaleContainerCleanupCheck().run(ctx)

    assert [s.container_state for s in checked.updates.get("state", ctx.state).pod_states] == [ContainerState.ABSENT]


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["wrong-owner", "name-prefix", "no-id-answer", "parked", "timeout", "daemon"])
async def test_pending_cleanup_requires_a_conclusive_inspect_on_the_original_host(missing):
    ctx, _ = _pending_cleanup_context(miner="other" if missing == "wrong-owner" else "miner-hotkey")
    run = ctx.ssh.run.side_effect
    inspections = []

    async def inspect(command, **kwargs):
        if not command.startswith("/usr/bin/docker inspect"):
            return await run(command, **kwargs)
        inspections.append(command)
        if missing == "timeout":
            raise TimeoutError
        targets = [STRAY_POD, *(STRAY_POD + suffix for suffix in PARKED_SUFFIXES), "b" * 64]
        if missing == "no-id-answer":
            targets.pop()
        elif missing == "parked":
            targets.pop(1)
        elif missing == "name-prefix":
            targets[0] += "0"
        stderr = "\n".join(f"error: no such container: {target}" for target in targets)
        return MagicMock(exit_status=1, stdout="", stderr="daemon unavailable" if missing == "daemon" else stderr)

    ctx.ssh.run.side_effect = inspect
    checked = await StaleContainerCleanupCheck().run(ctx)

    assert len(inspections) == (0 if missing == "wrong-owner" else 1)
    assert not checked.updates.get("state", ctx.state).pod_states


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "retained, answer, removed",
    [
        pytest.param(False, {"active": True}, False, id="rental-active"),
        pytest.param(False, {"active": False, "status": "DELETING"}, False, id="delete-still-cancellable"),
        pytest.param(
            False, {"active": False, "status": "DELETING", "cleanup_allowed": True}, False, id="old-permission"
        ),
        pytest.param(False, None, False, id="no-answer"),
        pytest.param(False, RuntimeError("backend down"), False, id="backend-error"),
        pytest.param(False, ENDED, True, id="rental-closed-here"),
        pytest.param(True, {"active": False, "status": "DELETING"}, False, id="stale-retained-list"),
        pytest.param(True, BALANCE_STOP, True, id="balance-stop-in-flight"),
        pytest.param(False, BALANCE_STOP, False, id="disk-not-yet-in-list"),
        pytest.param(False, {**BALANCE_STOP, "cleanup_allowed": True}, True, id="balance-stop-without-disk"),
        pytest.param(True, {"active": True, "status": "STOPPED"}, False, id="stopped-with-open-rental"),
        pytest.param(True, None, False, id="retained-no-answer"),
    ],
)
async def test_an_unlisted_pod_container_goes_only_on_the_backends_word(retained, answer, removed):
    ssh, rm_calls = _make_ssh_mock([STRAY_POD], {STRAY_POD: 7647})
    backend = AsyncMock()
    ctx = _cleanup_check_ctx([], [], backend=backend)
    kept = [STRAY_POD.removeprefix("pod_")] if retained else []
    rented = ctx.state.rented_data.model_copy(update={"retained_volume_pod_ids": kept})
    ctx = ctx.model_copy(
        update={
            "ssh": ssh,
            "services": build_services(container_cleanup=ContainerCleanup(), redis=ctx.services.redis, backend=backend),
            "state": dataclasses.replace(ctx.state, rented_data=rented),
        }
    )
    if isinstance(answer, Exception):
        backend.get_pod_rental_active.side_effect = answer
    else:
        backend.get_pod_rental_active.return_value = (
            PodRentalActiveResponse(**answer, executor_id=str(ctx.executor.uuid)) if answer else None
        )

    result = await StaleContainerCleanupCheck().run(ctx)

    assert result.event.what_we_saw["removed_containers"] == ([STRAY_POD] if removed else [])
    assert any("docker rm -f" in c and STRAY_POD in c for c in rm_calls) is removed
    assert not (retained and any("volume rm" in c for c in rm_calls))
    backend.get_pod_rental_active.assert_awaited_once_with(STRAY_POD.removeprefix("pod_"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer, exempt",
    [
        pytest.param(ENDED, True, id="rental-closed-here"),
        pytest.param(BALANCE_STOP, False, id="balance-stop-in-flight"),
    ],
)
async def test_a_balance_stopped_pod_removed_after_its_rental_closed_drops_its_gpu_process(answer, exempt):
    """lium-io#2605 stand check 2605-07: a retained-volume pod_ removed once its rental closed here has its GPU
    process dropped and its exemption written, as before; one whose rental is still open keeps counting."""
    from protocol.vc_protocol.compute_requests import PodRentalActiveResponse
    from services.task.checks.stale_container_cleanup import StaleContainerCleanupCheck
    from tests.helpers import build_services

    ssh, rm_calls = _make_ssh_mock([STRAY_POD], {STRAY_POD: 7647})
    backend = AsyncMock()
    redis = _DictRedis()
    process = {"pid": 4242, "container_name": STRAY_POD}
    ctx = _cleanup_check_ctx([], [process], backend=backend, redis=redis)
    rented = ctx.state.rented_data.model_copy(update={"retained_volume_pod_ids": [STRAY_POD.removeprefix("pod_")]})
    ctx = ctx.model_copy(
        update={
            "ssh": ssh,
            "services": build_services(container_cleanup=ContainerCleanup(), redis=redis, backend=backend),
            "state": dataclasses.replace(ctx.state, rented_data=rented),
        }
    )
    backend.get_pod_rental_active.return_value = PodRentalActiveResponse(**answer, executor_id=str(ctx.executor.uuid))

    result = await StaleContainerCleanupCheck().run(ctx)

    assert result.event.what_we_saw["removed_containers"] == [STRAY_POD]
    assert not any("volume rm" in c for c in rm_calls)
    gpu_processes = result.updates["state"].gpu_processes if "state" in result.updates else [process]
    assert gpu_processes == ([] if exempt else [process])
    assert (STRAY_POD in redis.hashes.get("reaped_gpu_exempt:executor-123", {})) is exempt


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "labelled, removed",
    [pytest.param(True, True, id="labelled-copy-goes"), pytest.param(False, False, id="unlabelled-kept")],
)
async def test_a_pod_copy_a_rent_retry_move_left_on_this_node_goes_on_the_fixed_rule(labelled, removed):
    """lium-io#2605 review: rent-retry closes the rental on A and puts the same pod id on B. The record names B, so
    on A no lookup ever confirms an end; a labelled copy past the grace goes as before this change."""
    from uuid import uuid4

    from protocol.vc_protocol.compute_requests import PodRentalActiveResponse
    from services.task.checks.stale_container_cleanup import StaleContainerCleanupCheck
    from tests.helpers import build_services

    unlabelled = () if labelled else (STRAY_POD,)
    ssh, rm_calls = _make_ssh_mock([STRAY_POD], {STRAY_POD: 7647}, unlabelled=unlabelled)
    backend = AsyncMock()
    ctx = _cleanup_check_ctx([], [], backend=backend)
    ctx = ctx.model_copy(
        update={
            "ssh": ssh,
            "services": build_services(container_cleanup=ContainerCleanup(), redis=ctx.services.redis, backend=backend),
        }
    )
    backend.get_pod_rental_active.return_value = PodRentalActiveResponse(active=True, executor_id=str(uuid4()))

    result = await StaleContainerCleanupCheck().run(ctx)

    assert result.event.what_we_saw["removed_containers"] == ([STRAY_POD] if removed else [])
    assert any("docker rm -f" in c and STRAY_POD in c for c in rm_calls) is removed


@pytest.mark.asyncio
async def test_an_unlisted_labelled_pod_container_is_kept_without_a_backend_to_ask(caplog):
    ssh, rm_calls = _make_ssh_mock([STRAY_POD], {STRAY_POD: 60})

    with caplog.at_level(logging.INFO, logger="services.container_cleanup"):
        result = await ContainerCleanup().cleanup(ssh, _listed(), EXECUTOR_UUID)

    assert result == (0, [], [])
    assert not any("docker rm -f" in c for c in rm_calls)
    assert "Keeping unlisted pod container" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name, pod_answer, filler_answer, ended",
    [
        (LEGACY_POD, {**ENDED, "executor_id": "THIS"}, None, True),  # owner matches
        (f"{LEGACY_POD}__prev", {**ENDED, "executor_id": "THIS"}, None, True),
        (LEGACY_POD, {**ENDED, "executor_id": "another-node"}, None, False),  # owner mismatches
        (LEGACY_POD, ENDED, None, False),  # owner missing: never matches
        # no close time: no proof Lium's rental ended
        (LEGACY_POD, {"active": False, "executor_id": "THIS"}, None, False),
        (LEGACY_POD, {"active": False, "cleanup_allowed": True, "executor_id": "THIS"}, None, False),
        (LEGACY_POD, {**BALANCE_STOP, "cleanup_allowed": True, "executor_id": "THIS"}, None, True),
        (LEGACY_POD, {"active": True}, None, False),
        (LEGACY_POD, None, None, False),  # no record (404) or the backend did not answer
        (LEGACY_FILLER, None, {"active": False, "status": "STOPPED", "executor_id": "THIS"}, True),
        (LEGACY_FILLER, None, {"active": False, "status": "FAILED", "executor_id": "x"}, False),
        (LEGACY_FILLER, None, {"active": False, "status": "STOPPED"}, False),  # owner missing
        (LEGACY_FILLER, None, {"active": False, "status": "STARTING"}, False),
        (LEGACY_FILLER, None, {"active": False}, False),  # no status: proves nothing
        (LEGACY_FILLER, None, None, False),
    ],
)
async def test_the_check_confirms_a_legacy_container_ended_from_the_backends_record(
    name, pod_answer, filler_answer, ended
):
    from protocol.vc_protocol.compute_requests import (
        FillerRunActiveResponse,
        PodRentalActiveResponse,
    )
    from services.task.checks.stale_container_cleanup import _lium_workload_ended_here

    backend = AsyncMock()
    ctx = _cleanup_check_ctx([], [], backend=backend)

    def answer(fields, model):
        if fields is None:
            return None
        if fields.get("executor_id") == "THIS":
            fields = {**fields, "executor_id": str(ctx.executor.uuid)}
        return model(**fields)

    backend.get_pod_rental_active.return_value = answer(pod_answer, PodRentalActiveResponse)
    backend.get_filler_run_active.return_value = answer(filler_answer, FillerRunActiveResponse)

    assert await _lium_workload_ended_here(ctx, name) is ended
    record_id = name.removesuffix("__prev").partition("_")[2]
    if name.startswith("filler_"):
        backend.get_filler_run_active.assert_awaited_once_with(record_id)
    else:
        backend.get_pod_rental_active.assert_awaited_once_with(record_id)


@pytest.mark.asyncio
async def test_a_hung_cleanup_gives_up_at_its_budget_and_the_cycle_goes_on(monkeypatch):
    """A slow dockerd held this step past the executor task's own timeout, so the cycle had no result."""
    from services.task.checks import stale_container_cleanup
    from services.task.checks.stale_container_cleanup import StaleContainerCleanupCheck

    monkeypatch.setattr(stale_container_cleanup, "STALE_CLEANUP_BUDGET_SECONDS", 0.05)
    ctx = _cleanup_check_ctx([], [])

    async def hang(**kwargs):
        await asyncio.sleep(60)

    ctx.services.container_cleanup.cleanup.side_effect = hang

    result = await asyncio.wait_for(StaleContainerCleanupCheck().run(ctx), timeout=5)

    assert result.passed is True
    assert result.event.reason_code == "STALE_CLEANUP_TIMED_OUT"
    assert not result.updates


@pytest.mark.asyncio
async def test_a_removal_before_a_hang_still_drops_the_removed_containers_gpu_processes(monkeypatch):
    """Review 4491995517: a timeout after an orphan with a GPU process was removed lost the exemption, so
    the fatal GPU check judged a container that is gone and a healthy node scored 0 for the cycle."""
    from protocol.vc_protocol.compute_requests import PodRentalActiveResponse
    from services.task.checks import stale_container_cleanup
    from services.task.checks.stale_container_cleanup import StaleContainerCleanupCheck

    monkeypatch.setattr(stale_container_cleanup, "STALE_CLEANUP_BUDGET_SECONDS", 0.05)
    name = "pod_00000000-0000-4000-8000-0000000000a1"
    backend = AsyncMock()
    reaped = {"pid": 1, "container_name": name}
    foreign = {"pid": 2, "container_name": "my_miner"}
    ctx = _cleanup_check_ctx([], [reaped, foreign], backend=backend)
    backend.get_pod_rental_active.return_value = PodRentalActiveResponse(
        active=False, rental_closed_at=CLOSED, executor_id=str(ctx.executor.uuid)
    )

    async def remove_then_hang(**kwargs):
        assert kwargs["reserve_removal"](name)
        await kwargs["on_removed"](name)
        await asyncio.sleep(60)  # a later docker call that never answers

    ctx.services.container_cleanup.cleanup.side_effect = remove_then_hang

    result = await asyncio.wait_for(StaleContainerCleanupCheck().run(ctx), timeout=5)

    assert result.event.reason_code == "STALE_CLEANUP_TIMED_OUT"
    assert result.updates["state"].gpu_processes == [foreign]


@pytest.mark.asyncio
async def test_slow_lookups_after_a_timeout_still_claim_what_is_already_confirmed(monkeypatch):
    """Review 4534599627: a slow backend lookup used the whole exemption budget before the claim ran, so
    the confirmed removal's GPU processes counted and GpuUsageCheck failed a healthy node."""
    from protocol.vc_protocol.compute_requests import PodRentalActiveResponse
    from services.task.checks import stale_container_cleanup
    from services.task.checks.stale_container_cleanup import StaleContainerCleanupCheck

    monkeypatch.setattr(stale_container_cleanup, "STALE_CLEANUP_BUDGET_SECONDS", 0.05)
    monkeypatch.setattr(stale_container_cleanup, "GPU_EXEMPTION_BUDGET_AFTER_TIMEOUT_SECONDS", 0.05)
    fast = "pod_00000000-0000-4000-8000-0000000000a1"
    slow = "pod_00000000-0000-4000-8000-0000000000a2"
    backend = AsyncMock()
    gone = {"pid": 1, "container_name": fast}
    other = {"pid": 2, "container_name": slow}
    ctx = _cleanup_check_ctx([], [gone, other], backend=backend)

    async def lookup(record_id):
        if record_id == slow.partition("_")[2]:
            await asyncio.sleep(60)  # a backend that never answers
        return PodRentalActiveResponse(active=False, rental_closed_at=CLOSED, executor_id=str(ctx.executor.uuid))

    backend.get_pod_rental_active.side_effect = lookup

    async def remove_both_then_hang(**kwargs):
        for name in (fast, slow):
            assert kwargs["reserve_removal"](name)
            await kwargs["on_removed"](name)
        await asyncio.sleep(60)

    ctx.services.container_cleanup.cleanup.side_effect = remove_both_then_hang

    result = await asyncio.wait_for(StaleContainerCleanupCheck().run(ctx), timeout=5)

    assert result.event.reason_code == "STALE_CLEANUP_TIMED_OUT"
    assert result.updates["state"].gpu_processes == [other]


@pytest.mark.asyncio
async def test_a_claim_slower_than_the_budget_still_exempts_the_removed_container(monkeypatch):
    """Rustam (lio#2075): a timeout during the claim left the exemption written, so the retry after it
    refused it and GpuUsageCheck failed the node."""
    from protocol.vc_protocol.compute_requests import PodRentalActiveResponse
    from services.task.checks import stale_container_cleanup
    from services.task.checks.stale_container_cleanup import StaleContainerCleanupCheck, _ReapedPodStateQueue

    monkeypatch.setattr(stale_container_cleanup, "STALE_CLEANUP_BUDGET_SECONDS", 0.05)
    name = "pod_00000000-0000-4000-8000-0000000000a1"
    backend = AsyncMock()
    gone = {"pid": 1, "container_name": name}
    foreign = {"pid": 2, "container_name": "my_miner"}
    ctx = _cleanup_check_ctx([], [gone, foreign], backend=backend)
    backend.get_pod_rental_active.return_value = PodRentalActiveResponse(
        active=False, rental_closed_at=CLOSED, executor_id=str(ctx.executor.uuid)
    )
    spent: set[str] = set()

    async def claim_written_then_slow(self, names):
        fresh = names - spent
        spent.update(names)
        await asyncio.sleep(0.1)  # the write landed; the answer comes after the budget
        return fresh

    monkeypatch.setattr(_ReapedPodStateQueue, "claim_gpu_exemptions", claim_written_then_slow)

    async def remove(**kwargs):
        assert kwargs["reserve_removal"](name)
        await kwargs["on_removed"](name)
        return 1, [name], []

    ctx.services.container_cleanup.cleanup.side_effect = remove

    result = await asyncio.wait_for(StaleContainerCleanupCheck().run(ctx), timeout=5)

    assert result.updates["state"].gpu_processes == [foreign]


@pytest.mark.asyncio
async def test_a_cache_sweep_cut_by_the_budget_does_not_run_again_next_cycle(monkeypatch):
    """Review 4491995523: an unstamped sweep repeats on a slow node every cycle and the reclaim after it never runs."""
    from services.task.checks import stale_container_cleanup
    from services.task.checks.stale_container_cleanup import StaleContainerCleanupCheck

    monkeypatch.setattr(stale_container_cleanup, "STALE_CLEANUP_BUDGET_SECONDS", 0.05)
    ctx = _cleanup_check_ctx([], [])
    sweep = ctx.services.container_cleanup.sweep_abandoned_download_temporaries

    async def hang(**kwargs):
        await asyncio.sleep(60)

    sweep.side_effect = hang
    check = StaleContainerCleanupCheck()

    await asyncio.wait_for(check.run(ctx), timeout=5)
    await asyncio.wait_for(check.run(ctx), timeout=5)

    assert sweep.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("drops", [False, True])
async def test_the_cleanup_runs_once_and_its_removed_filler_stays_excluded_when_the_session_drops(drops):
    """Review 4491939667 on #2080: a replay finds the filler gone and the exemption spent, and drops the update
    that removed its processes, so the tenant check would blame the stale busy-GPU reading on outside use."""
    import asyncssh
    from services.task.checks.stale_container_cleanup import StaleContainerCleanupCheck
    from services.task.pipeline import Pipeline

    name = "filler_00000000-0000-4000-8000-0000000000a1"
    redis = _DictRedis()
    holder: dict = {}
    ctx = holder["ctx"] = _cleanup_check_ctx(
        [name], [{"pid": 1, "container_name": name}], backend=_ended_here_backend(holder), redis=redis
    )
    ssh = MagicMock(spec=asyncssh.SSHClientConnection)
    ssh.is_closed.return_value = False
    ctx = holder["ctx"] = ctx.model_copy(update={"ssh": ssh})
    hset = redis.hset

    async def hset_then_drop(*args):
        await hset(*args)
        ssh.is_closed.return_value = drops  # the session closes while the exemption is written

    redis.hset = hset_then_drop
    check = StaleContainerCleanupCheck()
    runs = []
    run = check.run

    async def counted(c):
        runs.append(1)
        return await run(c)

    check.run = counted
    reconnect = AsyncMock()

    _, _, after = await Pipeline([check], AsyncMock(), reconnect=reconnect).run(ctx)

    assert len(runs) == 1 and not reconnect.called
    assert after.state.gpu_processes == []


@pytest.mark.asyncio
async def test_an_unlisted_filler_older_than_the_rented_list_goes_at_once_and_a_newer_one_stays():
    """DAH-7071: a filler_ container created before the rented list was read, and missing from it, goes once the
    backend's record says it ended; one whose record still runs (a late create callback) stays, and so does one
    created after the read, which may be a run the list does not show yet. pod_ keeps its grace."""
    import time

    from services.const import FILLER_LIST_READ_MARGIN_MINUTES

    read_minutes_ago = 3
    before_read = "filler_00000000-0000-4000-8000-0000000000b1"
    after_read = "filler_00000000-0000-4000-8000-0000000000b2"
    young_pod = "pod_00000000-0000-4000-8000-0000000000b3"
    late_callback = "filler_00000000-0000-4000-8000-0000000000b4"
    older = read_minutes_ago + FILLER_LIST_READ_MARGIN_MINUTES + 1
    assert older < FILLER_CONTAINER_GRACE_MINUTES  # the fixed grace alone would keep it
    ssh, rm_calls = _make_ssh_mock(
        containers=[before_read, after_read, young_pod, late_callback],
        ages_by_name={before_read: older, after_read: read_minutes_ago - 1, young_pod: older, late_callback: older},
    )
    ended = AsyncMock(side_effect=lambda name: name == before_read)
    rented_data = _real_rented_data(EXECUTOR_UUID, [LIVE_POD])
    rented_data.read_at = time.time() - read_minutes_ago * 60

    reserve = MagicMock(return_value=True)

    _, removed_names, _ = await ContainerCleanup().cleanup(
        ssh_client=ssh,
        rented_data=rented_data,
        executor_uuid=EXECUTOR_UUID,
        lium_workload_ended=ended,
        reserve_removal=reserve,
    )

    assert removed_names == [before_read]
    assert not any(name in c for c in rm_calls for name in (after_read, young_pod, late_callback))
    # the early path's backend lookup is the removal's lookup: no second slot is reserved for it
    assert before_read not in [call.args[0] for call in reserve.call_args_list]


def test_an_old_rented_list_read_never_waits_longer_than_the_fixed_grace():
    """DAH-7071: the filler_ age from a list read long ago is capped at the fixed grace."""
    import time

    rented_data = _real_rented_data(EXECUTOR_UUID, [LIVE_POD])
    rented_data.read_at = time.time() - 10 * FILLER_CONTAINER_GRACE_MINUTES * 60
    cleanup = ContainerCleanup()

    assert (
        cleanup._removal_age_minutes_for_unlisted_container("filler_00000000-0000-4000-8000-0000000000c1", rented_data)
        == FILLER_CONTAINER_GRACE_MINUTES
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "age_minutes, ended, removed",
    [
        (FILLER_CONTAINER_GRACE_MINUTES + 60, RuntimeError("no answer"), True),
        (FILLER_CONTAINER_GRACE_MINUTES + 60, False, True),
        (FILLER_CONTAINER_GRACE_MINUTES - 5, RuntimeError("no answer"), False),
        (FILLER_CONTAINER_GRACE_MINUTES - 5, False, False),
        (FILLER_CONTAINER_GRACE_MINUTES - 5, True, True),
    ],
)
async def test_an_unlisted_filler_is_gated_by_its_own_age(age_minutes, ended, removed):
    """DAH-7071: below the fixed grace an unlisted filler goes only when the backend says its run ended;
    past the grace it goes by the fixed rule whatever the backend answers, so it can never stay forever."""
    import time

    filler = "filler_00000000-0000-4000-8000-0000000000c1"
    ssh, rm_calls = _make_ssh_mock(containers=[filler, LIVE_FILLER], ages_by_name={filler: age_minutes, LIVE_FILLER: 600})
    lookup = AsyncMock(side_effect=ended) if isinstance(ended, Exception) else AsyncMock(return_value=ended)
    rented_data = _real_rented_data(EXECUTOR_UUID, [LIVE_POD], fillers=[LIVE_FILLER])
    rented_data.read_at = time.time() - 60

    _, removed_names, _ = await ContainerCleanup().cleanup(
        ssh_client=ssh,
        rented_data=rented_data,
        executor_uuid=EXECUTOR_UUID,
        lium_workload_ended=lookup,
        reserve_removal=MagicMock(return_value=True),
    )

    assert removed_names == ([filler] if removed else [])
    assert not any(LIVE_FILLER in c for c in rm_calls)


@pytest.mark.asyncio
async def test_the_check_removes_the_engy_caches_on_every_node_it_visits():
    from services.task.checks.stale_container_cleanup import StaleContainerCleanupCheck

    ctx = _cleanup_check_ctx([], [])
    ctx.services.container_cleanup.remove_engy_caches.return_value = 2

    result = await StaleContainerCleanupCheck().run(ctx)

    ctx.services.container_cleanup.remove_engy_caches.assert_awaited_once()
    assert result.event.what_we_saw["removed_engy_caches"] == 2
    # before the disk-tight reclaim: that one would take the Dolphin cache first
    called = [name for name, _, _ in ctx.services.container_cleanup.mock_calls]
    assert called.index("remove_engy_caches") < called.index("reclaim_dphn_cache_when_disk_is_tight")
