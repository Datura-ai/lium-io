"""DAH-8032: the scheduler's node list and backend data (src/scheduler/node_source.py, backend_data_source.py)."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from datura.requests.validator_requests import ExecutorInfo
from core.config import settings
from scheduler.backend_data_source import BackendDataUnavailable, RefreshedBackendDataSource
from scheduler.node_source import MinerNodeSource
from scheduler.targets import Node, RentedPod

from protocol.vc_protocol.compute_requests import (
    ManualRentalInfo,
    RentedExecutor,
    RentedExecutorsResponse,
)
from protocol.vc_protocol.compute_requests import (
    RentedPod as BackendRentedPod,
)


def build_backend_data(executors: dict[str, RentedExecutor] | None = None, **fields) -> RentedExecutorsResponse:
    return RentedExecutorsResponse(executors=executors or {}, **fields)


def build_rented_executor(miner_hotkey: str, pods: list[BackendRentedPod]) -> RentedExecutor:
    return RentedExecutor(
        miner_hotkey=miner_hotkey, executor_ip_address="10.0.0.1", executor_ip_port="8001", pods=pods
    )


def build_backend_pod(pod_id: str, *, ssh_port: int | None, status: str | None) -> BackendRentedPod:
    return BackendRentedPod(pod_id=pod_id, container_name=f"container_{pod_id}", ssh_port=ssh_port, status=status)


def build_listed_executors(executor_ids: list[str] | None) -> list[ExecutorInfo] | None:
    # the miner's answer: None when it did not answer
    if executor_ids is None:
        return None
    return [ExecutorInfo(uuid=executor_id, address="203.0.113.7", port=8001) for executor_id in executor_ids]


class FixedBackendDataSource:
    def __init__(self, backend_data: RentedExecutorsResponse) -> None:
        self.backend_data = backend_data

    async def get_backend_data(self) -> RentedExecutorsResponse:
        return self.backend_data


def build_node_source(
    executor_ids_by_miner_hotkey: dict[str, list[str] | None],
    backend_data: RentedExecutorsResponse,
    refresh_seconds: float = 60,
) -> MinerNodeSource:
    miners = [SimpleNamespace(hotkey=hotkey, coldkey=None) for hotkey in executor_ids_by_miner_hotkey]
    async def list_executors(miner) -> list[ExecutorInfo] | None:
        return build_listed_executors(executor_ids_by_miner_hotkey[miner.hotkey])

    miner_service = MagicMock(list_executors=AsyncMock(side_effect=list_executors))
    return MinerNodeSource(
        subtensor_client=MagicMock(get_miners=AsyncMock(return_value=miners)),
        miner_service=miner_service,
        backend_data_source=FixedBackendDataSource(backend_data),
        refresh_seconds=refresh_seconds,
    )


def build_backend_data_source(backend_answers: list, refresh_seconds: float = 60) -> RefreshedBackendDataSource:
    backend_client = MagicMock(get_rented_executors_now=AsyncMock(side_effect=backend_answers))
    return RefreshedBackendDataSource(backend_client=backend_client, refresh_seconds=refresh_seconds)


@pytest.mark.asyncio
async def test_backend_data_is_read_without_the_cycle_snapshot_block():
    backend_data = build_backend_data()
    source = build_backend_data_source([backend_data])

    held_backend_data = await source.get_backend_data()

    assert held_backend_data is backend_data
    source.backend_client.get_rented_executors_now.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_backend_data_is_read_once_within_the_refresh_period():
    first_backend_data = build_backend_data()
    source = build_backend_data_source([first_backend_data, build_backend_data()])

    await source.get_backend_data()
    held_backend_data = await source.get_backend_data()

    assert held_backend_data is first_backend_data
    assert source.backend_client.get_rented_executors_now.await_count == 1


@pytest.mark.asyncio
async def test_backend_data_is_read_again_after_the_refresh_period():
    second_backend_data = build_backend_data()
    source = build_backend_data_source([build_backend_data(), second_backend_data], refresh_seconds=0)

    await source.get_backend_data()
    held_backend_data = await source.get_backend_data()

    assert held_backend_data is second_backend_data


@pytest.mark.asyncio
async def test_concurrent_callers_share_one_backend_read():
    backend_data = build_backend_data()
    read_may_finish = asyncio.Event()

    async def read_slowly() -> RentedExecutorsResponse:
        await read_may_finish.wait()
        return backend_data

    source = build_backend_data_source([])
    source.backend_client.get_rented_executors_now = AsyncMock(side_effect=read_slowly)
    callers = asyncio.gather(source.get_backend_data(), source.get_backend_data())
    await asyncio.sleep(0)
    read_may_finish.set()

    answers = await callers

    assert answers == [backend_data, backend_data]
    assert source.backend_client.get_rented_executors_now.await_count == 1


@pytest.mark.asyncio
async def test_a_failed_backend_read_raises_instead_of_giving_the_older_answer():
    source = build_backend_data_source([build_backend_data(), None], refresh_seconds=0)
    await source.get_backend_data()

    with pytest.raises(BackendDataUnavailable):
        await source.get_backend_data()


@pytest.mark.asyncio
async def test_the_call_after_a_failed_backend_read_reads_again():
    backend_data = build_backend_data()
    source = build_backend_data_source([None, backend_data])
    with pytest.raises(BackendDataUnavailable):
        await source.get_backend_data()

    held_backend_data = await source.get_backend_data()

    assert held_backend_data is backend_data


@pytest.mark.asyncio
async def test_nodes_are_every_listed_node_merged_with_its_rental_state():
    rented_executor = build_rented_executor(
        "miner-a",
        [
            build_backend_pod("pod-running", ssh_port=2222, status="RUNNING").model_copy(update={"container_id": "created"}),
            build_backend_pod("pod-without-ssh", ssh_port=None, status="RUNNING"),
            build_backend_pod("pod-rebooting", ssh_port=2223, status="REBOOT_PENDING"),
        ],
    )
    source = build_node_source(
        {"miner-a": ["executor-idle", "executor-rented"]},
        build_backend_data({"executor-rented": rented_executor}),
    )

    nodes = await source.get_nodes()

    assert nodes == [
        Node(
            executor_id="executor-idle",
            miner_hotkey="miner-a",
            public_address="203.0.113.7",
            executor_port=8001,
            is_rented=False,
            rented_pods=(),
        ),
        Node(
            executor_id="executor-rented",
            miner_hotkey="miner-a",
            public_address="203.0.113.7",
            executor_port=8001,
            is_rented=True,
            rental_pod_ids=frozenset({"pod-running", "pod-without-ssh", "pod-rebooting"}),
            rented_pods=(
                RentedPod(
                    pod_id="pod-running",
                    executor_id="executor-rented",
                    node_ip_address="10.0.0.1",
                    ssh_port=2222,
                    container_name="container_pod-running",
                    container_id="created",
                ),
            ),
        ),
    ]


@pytest.mark.asyncio
async def test_a_miner_that_did_not_answer_contributes_no_nodes():
    source = build_node_source({"miner-a": ["executor-a"], "miner-b": None}, build_backend_data())

    nodes = await source.get_nodes()

    assert [node.executor_id for node in nodes] == ["executor-a"]


@pytest.mark.asyncio
async def test_a_rented_executor_no_miner_listed_is_still_a_node():
    rented_executor = build_rented_executor("miner-b", [build_backend_pod("pod-1", ssh_port=2222, status="RUNNING")])
    source = build_node_source({"miner-a": []}, build_backend_data({"executor-unlisted": rented_executor}))

    nodes = await source.get_nodes()

    assert nodes == [
        Node(
            executor_id="executor-unlisted",
            miner_hotkey="miner-b",
            public_address="10.0.0.1",
            is_rented=True,
            rental_pod_ids=frozenset({"pod-1"}),
            rented_pods=(
                RentedPod(
                    pod_id="pod-1",
                    executor_id="executor-unlisted",
                    node_ip_address="10.0.0.1",
                    ssh_port=2222,
                    container_name="container_pod-1",
                ),
            ),
        )
    ]


@pytest.mark.asyncio
async def test_a_listed_node_carries_its_miner_coldkey_and_a_node_only_the_backend_lists_carries_none():
    rented_executor = build_rented_executor("miner-b", [])
    source = build_node_source({"miner-a": ["executor-a"]}, build_backend_data({"executor-unlisted": rented_executor}))
    source.subtensor_client.get_miners.return_value[0].coldkey = "miner-a-coldkey"

    nodes = await source.get_nodes()

    assert {node.executor_id: node.miner_coldkey for node in nodes} == {
        "executor-a": "miner-a-coldkey",
        "executor-unlisted": None,
    }


@pytest.mark.asyncio
async def test_a_manually_rented_node_is_not_returned():
    rented_executor = build_rented_executor("miner-a", [build_backend_pod("pod-1", ssh_port=2222, status="RUNNING")])
    backend_data = build_backend_data(
        {"executor-manual": rented_executor},
        manual_rental_executors={"executor-manual": ManualRentalInfo(gpu_model="NVIDIA H100", gpu_count=8)},
    )
    source = build_node_source({"miner-a": ["executor-manual", "executor-idle"]}, backend_data)

    nodes = await source.get_nodes()

    assert nodes == [Node(
        executor_id="executor-idle",
        miner_hotkey="miner-a",
        public_address="203.0.113.7",
        executor_port=8001,
        is_rented=False,
        rented_pods=(),
    )]


@pytest.mark.asyncio
async def test_the_node_list_is_asked_once_within_the_refresh_period():
    source = build_node_source({"miner-a": ["executor-a"]}, build_backend_data())

    await source.get_nodes()
    await source.get_nodes()

    assert source.miner_service.list_executors.await_count == 1


@pytest.mark.asyncio
async def test_the_node_list_is_asked_again_after_the_refresh_period():
    source = build_node_source({"miner-a": ["executor-a"]}, build_backend_data(), refresh_seconds=0)

    await source.get_nodes()
    await source.get_nodes()

    assert source.miner_service.list_executors.await_count == 2


@pytest.mark.asyncio
async def test_a_node_keeps_the_id_the_miner_sent_and_matches_the_backend_rental_in_any_case():
    rented_executor = build_rented_executor("miner-a", [build_backend_pod("pod-1", ssh_port=2222, status="RUNNING")])
    source = build_node_source({"miner-a": ["EXECUTOR-A"]}, build_backend_data({"executor-a": rented_executor}))

    nodes = await source.get_nodes()

    assert nodes == [
        Node(
            executor_id="EXECUTOR-A",
            miner_hotkey="miner-a",
            public_address="203.0.113.7",
            executor_port=8001,
            is_rented=True,
            rental_pod_ids=frozenset({"pod-1"}),
            rented_pods=(
                RentedPod(
                    pod_id="pod-1",
                    executor_id="EXECUTOR-A",
                    node_ip_address="10.0.0.1",
                    ssh_port=2222,
                    container_name="container_pod-1",
                ),
            ),
        )
    ]


@pytest.mark.asyncio
async def test_a_manually_rented_node_absent_from_the_rented_executors_is_not_returned_in_any_id_case():
    backend_data = build_backend_data(
        manual_rental_executors={"executor-manual": ManualRentalInfo(gpu_model="NVIDIA H100", gpu_count=8)},
    )
    source = build_node_source({"miner-a": ["EXECUTOR-MANUAL"]}, backend_data)

    nodes = await source.get_nodes()

    assert nodes == []


@pytest.mark.asyncio
async def test_comparison_counts_all_fleet_ssh_targets_from_the_backend_snapshot(monkeypatch):
    monkeypatch.setattr(settings, "VALIDATION_COMPARISON_ENABLED", True)
    rented = build_rented_executor("miner", [
        build_backend_pod("first", ssh_port=22, status="RUNNING"),
        build_backend_pod("second", ssh_port=23, status="REBOOT_PENDING"),
        build_backend_pod("third", ssh_port=None, status="RUNNING"),
    ])
    backend = build_backend_data({"node": rented, "manual": rented}, manual_rental_executors={
        "manual": ManualRentalInfo(gpu_model="NVIDIA H100", gpu_count=8),
    })

    node, = await build_node_source({}, backend).get_nodes()

    assert node.fleet_ssh_target_count == 2
    assert [pod.pod_id for pod in node.rented_pods] == ["first"]


@pytest.mark.asyncio
async def test_a_manually_rented_node_no_miner_listed_is_not_returned():
    rented_executor = build_rented_executor("miner-b", [])
    backend_data = build_backend_data(
        {"executor-manual": rented_executor},
        manual_rental_executors={"executor-manual": ManualRentalInfo(gpu_model="NVIDIA H100", gpu_count=8)},
    )
    source = build_node_source({"miner-a": []}, backend_data)

    nodes = await source.get_nodes()

    assert nodes == []


@pytest.mark.asyncio
async def test_concurrent_callers_share_one_node_discovery():
    source = build_node_source({"miner-a": ["executor-a"]}, build_backend_data())
    finish_listing = asyncio.Event()

    async def list_executors_slowly(miner) -> list[ExecutorInfo] | None:
        await finish_listing.wait()
        return build_listed_executors(["executor-a"])

    source.miner_service.list_executors = AsyncMock(side_effect=list_executors_slowly)
    callers = asyncio.gather(source.get_nodes(), source.get_nodes())
    await asyncio.sleep(0.01)

    finish_listing.set()
    first_nodes, second_nodes = await callers

    assert source.miner_service.list_executors.await_count == 1
    assert first_nodes == second_nodes == [
        Node(
            executor_id="executor-a",
            miner_hotkey="miner-a",
            public_address="203.0.113.7",
            executor_port=8001,
            is_rented=False,
            rented_pods=(),
        )
    ]


@pytest.mark.asyncio
async def test_the_call_after_a_failed_node_discovery_discovers_again():
    source = build_node_source({"miner-a": ["executor-a"]}, build_backend_data())
    answering_miners = [SimpleNamespace(hotkey="miner-a", coldkey=None)]
    source.subtensor_client.get_miners.side_effect = [RuntimeError("chain down"), answering_miners]
    with pytest.raises(RuntimeError):
        await source.get_nodes()

    nodes = await source.get_nodes()

    assert [node.executor_id for node in nodes] == ["executor-a"]


@pytest.mark.asyncio
@pytest.mark.parametrize("miner,expected_count", [("owner", 4), ("different", None)])
async def test_shadow_gpu_allocation_belongs_to_the_validated_registration(monkeypatch, miner, expected_count):
    monkeypatch.setattr(settings, "VALIDATION_COMPARISON_ENABLED", True)
    pod = build_backend_pod("pod", ssh_port=10001, status="RUNNING")
    pod.gpu_count = 4
    source = build_node_source({miner: ["node"]}, build_backend_data({"node": build_rented_executor("owner", [pod])}))

    nodes = await source.get_nodes()

    assert nodes[0].owned_rental_gpu_count == expected_count
    assert nodes[0].rental_registration_conflict == (miner != "owner")
