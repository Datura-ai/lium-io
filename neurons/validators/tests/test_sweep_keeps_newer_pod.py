"""DAH-5392: a delayed create's stale sweep never removes a newer create's `pod_*` on a split node.

Create A's active_container_names are built by the backend before it sends A; if A waits (the per-node
create exclusion) and create B runs first, B's pod is not on A's list. The sweep removes an unlisted
`pod_*` (and its volume) only when the backend confirms its rental closed; anything else keeps it.
"""

from __future__ import annotations

import asyncio
import uuid
from unittest.mock import AsyncMock, Mock

import pytest

import services.docker_service as ds_module
from protocol.vc_protocol.compute_requests import (
    PodRentalActiveResponse,
    RentedExecutor,
    RentedExecutorsResponse,
    RentedPod,
)
from services.docker_service import DockerService, own_sweep_removals

NEWER = "11111111-1111-1111-1111-111111111111"
LEFTOVER = "22222222-2222-2222-2222-222222222222"
CLOSED = PodRentalActiveResponse(active=False, rental_closed_at="2026-12-15T15:00:00Z")
ACTIVE = PodRentalActiveResponse(active=True, status="PENDING")


ELSEWHERE = "33333333-3333-3333-3333-333333333333"


def _snapshot(*retained: str) -> AsyncMock:
    """A successful fleet answer: it lists a live pod on another node, as a real one always does."""
    pod = RentedPod(pod_id=ELSEWHERE, container_name=f"pod_{ELSEWHERE}")
    executor = RentedExecutor(miner_hotkey="m", executor_ip_address="node.example", executor_ip_port="1", pods=[pod])
    return AsyncMock(
        return_value=RentedExecutorsResponse(executors={"elsewhere": executor}, retained_container_names=list(retained))
    )


@pytest.fixture(autouse=True)
def _no_sweeps_from_other_tests():
    own_sweep_removals.clear()


@pytest.fixture
def retry_ssh_mock(monkeypatch):
    mock = AsyncMock()
    monkeypatch.setattr(ds_module, "retry_ssh_command", mock)
    return mock


async def _sweep(
    answers: dict, retry_ssh_mock, backend: bool = True, snapshot: AsyncMock | None = None, probe: str | None = None
) -> tuple[list[str], str]:
    async def rental_active(pod_id):
        answer = answers[pod_id]
        if isinstance(answer, BaseException):
            raise answer
        return answer

    backend_client = (
        Mock(get_pod_rental_active=AsyncMock(side_effect=rental_active), get_rented_executors_now=snapshot or _snapshot())
        if backend
        else None
    )
    svc = DockerService(
        ssh_service=Mock(),
        redis_service=Mock(
            get=AsyncMock(return_value=None), hgetall=AsyncMock(return_value={probe.encode(): b"m"} if probe else {})
        ),
        attestation_service=Mock(),
        backend_client=backend_client,
    )
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=Mock(exit_status=0, stdout=f"pod_target\npod_{NEWER}\npod_{LEFTOVER}\n", stderr=""))
    removed = await svc.clean_existing_containers(
        ssh_client=ssh_client, default_extra={"executor_uuid": "node"}, pod_name="pod_target", active_container_names=[]
    )
    if backend_client is not None:
        # the create's own container is never asked about: its handling is unchanged
        assert sorted(call.args[0] for call in backend_client.get_pod_rental_active.await_args_list) == [
            pod for pod in (NEWER, LEFTOVER) if pod != probe
        ]
    return removed, " ".join(call.args[1] for call in retry_ssh_mock.await_args_list)


@pytest.mark.asyncio
async def test_an_active_pod_is_kept_and_a_closed_leftover_removed_with_its_volume(retry_ssh_mock):
    removed, sent = await _sweep({NEWER: ACTIVE, LEFTOVER: CLOSED}, retry_ssh_mock)

    assert removed == ["pod_target", f"pod_{LEFTOVER}"]
    assert f"pod_{NEWER}" not in sent and f"volume_{NEWER}" not in sent
    assert f"volume_{LEFTOVER}" in sent


@pytest.mark.parametrize(
    "answer",
    [
        None,
        ACTIVE,
        RuntimeError("backend down"),
        TimeoutError(),
        PodRentalActiveResponse(active=False),
        PodRentalActiveResponse(active=False, status="DELETING", cleanup_allowed=True),
        PodRentalActiveResponse(active=False, status="DELETING", balance_cleanup_allowed=True),
    ],
    ids=["no-answer", "active", "error", "timeout", "unknown", "old-permission", "balance-disk"],
)
@pytest.mark.asyncio
async def test_a_pod_whose_rental_is_not_confirmed_closed_is_kept_with_its_volume(retry_ssh_mock, answer):
    removed, sent = await _sweep({NEWER: answer, LEFTOVER: answer}, retry_ssh_mock)

    assert removed == ["pod_target"]
    assert f"volume_{NEWER}" not in sent and f"volume_{LEFTOVER}" not in sent


@pytest.mark.asyncio
async def test_a_balance_stop_without_a_disk_can_still_be_removed(retry_ssh_mock):
    balance_stop = PodRentalActiveResponse(
        active=False, status="DELETING", cleanup_allowed=True, balance_cleanup_allowed=True
    )

    removed, sent = await _sweep({NEWER: ACTIVE, LEFTOVER: balance_stop}, retry_ssh_mock)

    assert removed == ["pod_target", f"pod_{LEFTOVER}"]
    assert f"volume_{LEFTOVER}" in sent


@pytest.mark.asyncio
async def test_a_closed_pod_the_backend_retains_is_kept_with_its_volume(retry_ssh_mock):
    """A moved pod's old container is kept on the node it left until the backend's removal time, and its
    rental is always closed: a create there keeps it as the stale reapers do."""
    removed, sent = await _sweep(
        {NEWER: CLOSED, LEFTOVER: CLOSED}, retry_ssh_mock, snapshot=_snapshot(f"pod_{LEFTOVER}")
    )
    assert removed == ["pod_target", f"pod_{NEWER}"]
    assert f"pod_{LEFTOVER}" not in sent and f"volume_{LEFTOVER}" not in sent
    assert f"volume_{NEWER}" in sent


@pytest.mark.parametrize(
    "snapshot",
    [AsyncMock(return_value=None), AsyncMock(side_effect=RuntimeError("backend down")), AsyncMock(side_effect=TimeoutError())],
    ids=["no-answer", "error", "timeout"],
)
@pytest.mark.asyncio
async def test_a_closed_pod_is_kept_when_the_retained_list_cannot_be_read(retry_ssh_mock, snapshot):
    removed, sent = await _sweep({NEWER: CLOSED, LEFTOVER: CLOSED}, retry_ssh_mock, snapshot=snapshot)

    assert removed == ["pod_target"]
    assert f"volume_{NEWER}" not in sent and f"volume_{LEFTOVER}" not in sent


@pytest.mark.asyncio
async def test_a_closed_pod_is_kept_when_the_fleet_answer_lists_nothing(retry_ssh_mock):
    """A successful but empty fleet answer is a backend hiccup to the stale reapers (rented_list_unknown_reason):
    it cannot show that a closed pod is not retained, so the create's sweep keeps the pod as they do."""
    empty = AsyncMock(return_value=RentedExecutorsResponse(executors={}, retained_container_names=[]))
    removed, sent = await _sweep({NEWER: CLOSED, LEFTOVER: CLOSED}, retry_ssh_mock, snapshot=empty)

    assert removed == ["pod_target"]
    assert f"volume_{NEWER}" not in sent and f"volume_{LEFTOVER}" not in sent


@pytest.mark.asyncio
async def test_a_hung_retained_list_read_is_bounded_and_keeps_the_pod(retry_ssh_mock, monkeypatch):
    monkeypatch.setattr(ds_module, "_POD_RENTAL_ACTIVE_TIMEOUT_SECONDS", 0.05)

    async def hang():
        await asyncio.sleep(3600)

    loop = asyncio.get_running_loop()
    started = loop.time()
    removed, _ = await _sweep({NEWER: CLOSED, LEFTOVER: CLOSED}, retry_ssh_mock, snapshot=AsyncMock(side_effect=hang))

    assert removed == ["pod_target"]
    assert loop.time() - started < 1


@pytest.mark.parametrize(
    "snapshot",
    [AsyncMock(return_value=None), AsyncMock(return_value=RentedExecutorsResponse(executors={}, retained_container_names=[]))],
    ids=["no-answer", "empty"],
)
@pytest.mark.asyncio
async def test_our_own_probe_pod_goes_whatever_the_backend_answers(retry_ssh_mock, snapshot):
    """Review of #2973: it holds the ports a renter's create was just given, and the backend does not know it."""
    removed, sent = await _sweep({NEWER: CLOSED}, retry_ssh_mock, snapshot=snapshot, probe=LEFTOVER)

    assert removed == ["pod_target", f"pod_{LEFTOVER}"]
    assert f"volume_{LEFTOVER}" in sent and f"volume_{NEWER}" not in sent


@pytest.mark.parametrize("suffix", ["__prev", "__stopped"])
@pytest.mark.asyncio
async def test_a_parked_twin_of_a_retained_pod_is_kept(retry_ssh_mock, suffix):
    backend_client = Mock(get_pod_rental_active=AsyncMock(return_value=CLOSED), get_rented_executors_now=_snapshot(f"pod_{LEFTOVER}"))
    svc = DockerService(ssh_service=Mock(), redis_service=Mock(), attestation_service=Mock(), backend_client=backend_client)
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=Mock(exit_status=0, stdout=f"pod_{LEFTOVER}{suffix}\n", stderr=""))

    assert await svc.clean_existing_containers(ssh_client=ssh_client, default_extra={}, pod_name="pod_target") == []


@pytest.mark.asyncio
async def test_no_backend_client_keeps_every_unlisted_pod(retry_ssh_mock):
    removed, sent = await _sweep({}, retry_ssh_mock, backend=False)

    assert removed == ["pod_target"]
    assert "volume_1" not in sent and "volume_2" not in sent


@pytest.mark.asyncio
async def test_a_name_that_is_no_backend_pod_is_removed_without_asking(retry_ssh_mock):
    backend_client = Mock(get_pod_rental_active=AsyncMock())
    svc = DockerService(ssh_service=Mock(), redis_service=Mock(), attestation_service=Mock(), backend_client=backend_client)
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=Mock(exit_status=0, stdout="pod_stale\npod_stale__prev\n", stderr=""))

    removed = await svc.clean_existing_containers(ssh_client=ssh_client, default_extra={}, pod_name="pod_target")

    assert removed == ["pod_stale", "pod_stale__prev"]
    backend_client.get_pod_rental_active.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_hung_backend_answer_is_bounded_and_keeps_the_pod(retry_ssh_mock, monkeypatch):
    monkeypatch.setattr(ds_module, "_POD_RENTAL_ACTIVE_TIMEOUT_SECONDS", 0.01)
    never = asyncio.get_running_loop().create_future()

    async def hang(_pod_id):
        return await never

    svc = DockerService(
        ssh_service=Mock(),
        redis_service=Mock(),
        attestation_service=Mock(),
        backend_client=Mock(get_pod_rental_active=hang),
    )
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=Mock(exit_status=0, stdout=f"pod_{NEWER}\n", stderr=""))

    assert await svc.clean_existing_containers(ssh_client=ssh_client, default_extra={}, pod_name="pod_target") == []


@pytest.mark.asyncio
async def test_lookups_are_capped_per_sweep_and_unchecked_pods_kept(retry_ssh_mock):
    """A provider can leave thousands of stopped pod_<uuid> containers: one sweep asks about at most the cap."""
    cap = ds_module.MAX_UNLISTED_POD_LOOKUPS
    ids = [f"{i:08d}-0000-0000-0000-000000000000" for i in range(cap + 5)]
    backend_client = Mock(get_pod_rental_active=AsyncMock(return_value=CLOSED), get_rented_executors_now=_snapshot())
    svc = DockerService(
        ssh_service=Mock(),
        redis_service=Mock(get=AsyncMock(return_value=None)),
        attestation_service=Mock(),
        backend_client=backend_client,
    )
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=Mock(exit_status=0, stdout="".join(f"pod_{i}\n" for i in ids), stderr=""))

    removed = await svc.clean_existing_containers(
        ssh_client=ssh_client, default_extra={}, pod_name="pod_target", active_container_names=[]
    )

    asked = {call.args[0] for call in backend_client.get_pod_rental_active.await_args_list}
    assert len(asked) == backend_client.get_pod_rental_active.await_count == cap
    assert sorted(removed) == sorted(f"pod_{i}" for i in asked)
    sent = " ".join(call.args[1] for call in retry_ssh_mock.await_args_list)
    for unchecked in set(ids) - asked:
        assert f"pod_{unchecked}" not in removed and f"pod_{unchecked}" not in sent


@pytest.mark.asyncio
async def test_many_listed_pods_are_read_a_bounded_number_at_a_time(monkeypatch):
    monkeypatch.setattr(ds_module, "MAX_UNLISTED_POD_LOOKUPS", 500)
    # a provider's docker ps can list thousands of pod_<uuid> names; one backend read per name, never all at once
    running = peak = 0

    async def rental_active(_pod_id):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0)
        running -= 1
        return CLOSED

    backend_client = Mock(get_pod_rental_active=AsyncMock(side_effect=rental_active))
    svc = DockerService(ssh_service=Mock(), redis_service=Mock(), attestation_service=Mock(), backend_client=backend_client)
    names = [f"pod_{uuid.uuid4()}" for _ in range(500)]

    closed = await svc._pods_with_closed_rental(names, {})

    assert closed == set(names)
    assert backend_client.get_pod_rental_active.await_count == 500
    assert peak == ds_module._POD_RENTAL_READS_AT_ONCE


@pytest.mark.asyncio
async def test_a_stalled_backend_holds_a_long_sweep_one_timeout_window_not_one_per_batch(monkeypatch):
    monkeypatch.setattr(ds_module, "_POD_RENTAL_ACTIVE_TIMEOUT_SECONDS", 0.05)

    calls = 0

    async def hang(_pod_id):
        nonlocal calls
        calls += 1
        await asyncio.sleep(3600)

    svc = DockerService(ssh_service=Mock(), redis_service=Mock(), attestation_service=Mock(), backend_client=Mock(get_pod_rental_active=hang))
    names = [f"pod_{uuid.uuid4()}" for _ in range(500)]
    loop = asyncio.get_running_loop()
    started = loop.time()

    closed = await svc._pods_with_closed_rental(names, {})

    assert closed == set()
    # 32 batches of 16 would wait 32 windows, and no read starts once the deadline has passed
    assert loop.time() - started < 0.05 * 4
    assert calls == ds_module._POD_RENTAL_READS_AT_ONCE


@pytest.mark.asyncio
async def test_a_long_list_runs_a_bounded_number_of_tasks():
    tasks_seen = 0

    async def rental_active(_pod_id):
        nonlocal tasks_seen
        tasks_seen = max(tasks_seen, len(asyncio.all_tasks()))
        await asyncio.sleep(0)
        return CLOSED

    svc = DockerService(
        ssh_service=Mock(), redis_service=Mock(), attestation_service=Mock(),
        backend_client=Mock(get_pod_rental_active=AsyncMock(side_effect=rental_active)),
    )

    await svc._pods_with_closed_rental([f"pod_{uuid.uuid4()}" for _ in range(500)], {})

    # the test's own task plus one per worker, never one per name
    assert tasks_seen <= ds_module._POD_RENTAL_READS_AT_ONCE + 1
