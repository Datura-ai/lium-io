"""Observe only: the once-per-cycle SSH probe of every rented pod.

What one probe reads (``tcp_connect_fault``), which pods are probed and when the cycle's observations
say the outage is ours (``probe_rented_pods``), how they ride on the node's result (``attach_pod_ssh``),
and the observations-only result for a rented node the cycle has no result for (``pod_ssh_only_results``).
"""
from unittest.mock import AsyncMock, patch

import pytest
from protocol.vc_protocol.compute_requests import (
    ManualRentalInfo,
    RentedExecutor,
    RentedExecutorsResponse,
    RentedPod,
)
from protocol.vc_protocol.validator_requests import (
    PodSshObservation,
    PodSshResult,
)
from services.machine_spec_publisher import MachineSpecPublisher
from services.pod_ssh_probe import (
    pod_ssh_only_results,
)

JOB_BATCH_ID = "2026-09-25 10:15:00"


def _pod(pod_id: str, *, ssh_port: int | None = 40100, status: str | None = "RUNNING") -> RentedPod:
    return RentedPod(pod_id=pod_id, container_name=f"c-{pod_id}", ssh_port=ssh_port, status=status)


def _rented(
    executors: dict[str, list[RentedPod]], *, manual: tuple[str, ...] = ()
) -> RentedExecutorsResponse:
    return RentedExecutorsResponse(
        executors={
            uuid: RentedExecutor(
                miner_hotkey=f"hk-{uuid}",
                executor_ip_address=f"198.51.100.{i + 1}",
                executor_ip_port="9001",
                pods=pods,
            )
            for i, (uuid, pods) in enumerate(executors.items())
        },
        manual_rental_executors={
            uuid: ManualRentalInfo(gpu_model="H100", gpu_count=1) for uuid in manual
        },
    )


def _obs(pod_id: str, result: PodSshResult = PodSshResult.BANNER) -> PodSshObservation:
    return PodSshObservation(pod_id=pod_id, result=result)


@pytest.mark.asyncio
async def test_an_unverified_ssh_host_key_is_not_forwarded():

    results = pod_ssh_only_results(
        _rented({"E2": [_pod("p2")]}),
        {"e2": [_obs("p2")]},
        reported=set(),
        job_batch_id=JOB_BATCH_ID,
    )["hk-E2"]
    results[0].executor_info.ssh_host_key = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKey root@node"
    assert results[0].ssh_host_key_verified is False
    service = MachineSpecPublisher(AsyncMock())

    with patch("services.machine_spec_publisher.settings") as settings:
        settings.DRY_RUN = False
        await MachineSpecPublisher.publish_machine_specs(
            service, results, "hk-E2", "ck-E2", is_whole_miner_batch=False
        )

    (_channel, payload), _ = service.redis_service.publish.call_args
    assert payload["ssh_host_key"] is None
