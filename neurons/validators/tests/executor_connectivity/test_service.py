import dataclasses

import pytest

from services.executor_connectivity_service import ExecutorConnectivityService, PortPair
from services.executor_connectivity.models import PortRangeResult, PortVerificationResult


@pytest.mark.asyncio
async def test_verify_ports_successful_flow(
    mock_ssh_client,
    sample_executor_info,
    mocker,
):
    miner_hotkey = "test_miner"
    rented_ports = [8000, 8001]
    rented_pod_names = ["pod_1", "pod_2"]

    selected = (PortPair(9000, 9000), PortPair(9001, 9001), PortPair(9002, 9002))
    successful = (PortPair(9001, 9001), PortPair(9002, 9002))

    orchestrator = mocker.Mock()
    orchestrator.verify = mocker.AsyncMock(
        return_value=PortVerificationResult(
            selected_ports=selected,
            successful_ports=successful,
            failed_ports=tuple(),
            dind_port=selected[0],
            dind_ok=True,
            sysbox_runtime=False,
            status="ok",
        )
    )

    executor_service = ExecutorConnectivityService(
        orchestrator=orchestrator,
    )

    result = await executor_service.verify_ports(
        mock_ssh_client,
        miner_hotkey,
        sample_executor_info,
        rented_ports=rented_ports,
        rented_pod_names=rented_pod_names,
    )

    assert result.status == "ok"
    assert result.elapsed_sec is not None

    orchestrator.verify.assert_called_once()


@pytest.mark.asyncio
async def test_verify_ports_non_ok_status_skips_persist(
    mock_ssh_client,
    sample_executor_info,
    mocker,
):
    miner_hotkey = "test_miner"

    selected = (PortPair(9000, 9000),)

    orchestrator = mocker.Mock()
    orchestrator.verify = mocker.AsyncMock(
        return_value=PortVerificationResult(
            selected_ports=selected,
            successful_ports=tuple(),
            failed_ports=selected,
            dind_port=selected[0],
            dind_ok=False,
            sysbox_runtime=False,
            status="no_working_ports",
        )
    )

    executor_service = ExecutorConnectivityService(
        orchestrator=orchestrator,
    )

    result = await executor_service.verify_ports(
        mock_ssh_client,
        miner_hotkey,
        sample_executor_info,
    )

    assert result.status == "no_working_ports"
    assert result.elapsed_sec is not None

    orchestrator.verify.assert_called_once()


@pytest.mark.asyncio
async def test_verify_ports_merges_rented_and_filler_ports(
    mock_ssh_client,
    sample_executor_info,
    mocker,
):
    # DAH-2527: filler ports arrive separately so rented_ports keeps meaning "has a rental",
    # but the orchestrator below must receive them as one set of taken ports
    orchestrator = mocker.Mock()
    orchestrator.verify = mocker.AsyncMock(
        return_value=PortVerificationResult(
            selected_ports=tuple(),
            successful_ports=tuple(),
            failed_ports=tuple(),
            dind_port=None,
            dind_ok=False,
            sysbox_runtime=False,
            status="no_ports",
        )
    )

    executor_service = ExecutorConnectivityService(orchestrator=orchestrator)

    await executor_service.verify_ports(
        mock_ssh_client,
        "test_miner",
        sample_executor_info,
        rented_ports=[40100],
        filler_ports=[40001, 40003],
    )

    passed = orchestrator.verify.call_args.kwargs
    assert set(passed["unavailable_ports"]) == {40001, 40003, 40100}
    assert "rented_ports" not in passed


@pytest.mark.asyncio
async def test_verify_ports_passes_the_range_tallies_through(
    mock_ssh_client, sample_executor_info, mocker
):
    ranges = (PortRangeResult(first=9000, last=9004, declared=5, probed=3, answered=2),)
    orchestrator = mocker.Mock()
    orchestrator.verify = mocker.AsyncMock(
        return_value=PortVerificationResult(
            selected_ports=(PortPair(9000, 9000),),
            successful_ports=(PortPair(9000, 9000),),
            failed_ports=tuple(),
            dind_port=PortPair(9000, 9000),
            dind_ok=True,
            sysbox_runtime=False,
            status="ok",
            port_ranges=ranges,
        )
    )

    result = await ExecutorConnectivityService(orchestrator=orchestrator).verify_ports(
        mock_ssh_client, "test_miner", sample_executor_info
    )

    assert result.port_ranges == ranges


@pytest.mark.asyncio
async def test_verify_ports_hands_back_every_field_the_orchestrator_measured(
    mock_ssh_client, sample_executor_info, mocker
):
    # DAH-7833 review: the service rebuilt the result field by field and dropped batch_start_hung, so a hung batch
    # start never reached PortConnectivityCheck; only sysbox_runtime (its fallback) and elapsed_sec are its own
    measured = PortVerificationResult(
        selected_ports=(PortPair(9000, 9000),),
        successful_ports=tuple(),
        failed_ports=(PortPair(9000, 9000),),
        dind_port=PortPair(9001, 9001),
        dind_ok=True,
        sysbox_runtime=True,
        status="ok",
        error="e",
        probe_tier="t",
        declared_port_count=5,
        sysbox_measured=True,
        host_runtime_fault=True,
        connection_lost=True,
        dind_skipped=True,
        batch_start_hung=True,
    )
    orchestrator = mocker.Mock()
    orchestrator.verify = mocker.AsyncMock(return_value=measured)

    result = await ExecutorConnectivityService(orchestrator=orchestrator).verify_ports(
        mock_ssh_client, "test_miner", sample_executor_info
    )

    own = {"sysbox_runtime", "elapsed_sec"}
    assert {f.name: getattr(result, f.name) for f in dataclasses.fields(result) if f.name not in own} == {
        f.name: getattr(measured, f.name) for f in dataclasses.fields(measured) if f.name not in own
    }
